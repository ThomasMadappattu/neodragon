"""
Neodragon DiT -> ONNX helpers (shared by export_dit_onnx.py and bench_dit_ort.py).

Idea
----
The DiT is called once per (latent frame, pyramid stage) with a token sequence whose
length grows with the frame history. NPUs want static shapes, so:

  * everything that depends on the history (patch embedding + sincos pos-embed,
    attention mask, temporal RoPE, timestep/pooled embedding) is computed in Python,
  * only the transformer core goes into ONNX, one graph per block,
  * the image-token axis is padded to a fixed per-stage bucket and masked out.

RoPE is passed as interleaved cos / signed-sin tensors and the pair-swap is a
64x64 permutation matmul, so every tensor in the graph is <= 4-D (QNN / LiteRT GPU
choke on the original 5-D / 6-D tensors).
"""
import os
import sys

import torch
import torch.nn.functional as F
from einops import rearrange

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# Import the DiT sub-package directly so neodragon/__init__.py (text encoders,
# SSD-1B, safety checker ...) is not pulled in.
sys.path.insert(0, os.path.join(REPO, "neodragon"))
from pyramid_mmdit import PyramidMMDiT  # noqa: E402

DIT_SUBFOLDER = "diffusion_transformer_320p"  # the hybrid-mode (step-distilled) DiT
TEXT_LEN = 128
NUM_STAGES = 3
# Max image tokens per DiT call for 320x512, 49 frames (13 latent frames):
#   stage0: 40*(u+1)            -> 520 at u=12
#   stage1: 160 + 40*(u-1) + 160 -> 760
#   stage2: 640 + 160 + 40*(u-2) + 640 -> 1840
STAGE_MAX_TOKENS = {0: 520, 1: 760, 2: 1840}
MASK_NEG = -1.0e4
INPUT_NAMES = ["x", "c", "temb", "bias", "cos", "sin"]


def download_dit(cache_dir=None):
    from huggingface_hub import snapshot_download

    cache_dir = cache_dir or os.path.join(REPO, "models", "hf_cache")
    path = snapshot_download(
        "Qualcomm-AI-Research/Neodragon",
        allow_patterns=[f"{DIT_SUBFOLDER}/*"],
        cache_dir=cache_dir,
    )
    return os.path.join(path, DIT_SUBFOLDER)


def load_dit(model_dir=None):
    model_dir = model_dir or download_dit()
    dit = PyramidMMDiT.from_pretrained(model_dir, torch_dtype=torch.float32)
    return dit.eval().requires_grad_(False)


# --------------------------------------------------------------------------- #
# Transformer block, rewritten with static-shape friendly ops                 #
# --------------------------------------------------------------------------- #
def _swap_pairs_matrix(hd):
    p = torch.zeros(hd, hd)
    idx = torch.arange(0, hd, 2)
    p[idx + 1, idx] = 1.0
    p[idx, idx + 1] = 1.0
    return p


class BlockCore(torch.nn.Module):
    """One JointTransformerBlock (+ norm_out/proj_out head for the last block)."""

    def __init__(self, blk, head=None):
        super().__init__()
        self.blk = blk
        self.pre_only = blk.context_pre_only
        self.heads = blk.attn.heads
        self.hd = blk.attn.inner_dim // self.heads
        self.register_buffer("P", _swap_pairs_matrix(self.hd), persistent=False)
        self.norm_out = head[0] if head is not None else None
        self.proj_out = head[1] if head is not None else None
        if self.pre_only:
            assert head is not None, "last block needs the output head"

    def _rope(self, t, cos, sin):
        return t * cos + torch.matmul(t, self.P) * sin

    def _split_heads(self, t):  # [1, n, D] -> [1, H, n, hd]
        return t.reshape(1, -1, self.heads, self.hd)

    def forward(self, x, c, temb, bias, cos, sin):
        b, a = self.blk, self.blk.attn
        L = c.shape[1]
        st = F.silu(temb)

        e = b.norm1.linear(st).unsqueeze(1)
        sh_msa, sc_msa, g_msa, sh_mlp, sc_mlp, g_mlp = e.chunk(6, dim=2)
        nx = b.norm1.norm(x) * (1 + sc_msa) + sh_msa

        ec = b.norm1_context.linear(st).unsqueeze(1)
        if self.pre_only:
            c_sc, c_sh = ec.chunk(2, dim=2)
            nc = b.norm1_context.norm(c) * (1 + c_sc) + c_sh
        else:
            c_sh_msa, c_sc_msa, c_g_msa, c_sh_mlp, c_sc_mlp, c_g_mlp = ec.chunk(6, dim=2)
            nc = b.norm1_context.norm(c) * (1 + c_sc_msa) + c_sh_msa

        q = a.norm_q(self._split_heads(a.to_q(nx))).transpose(1, 2)
        k = a.norm_k(self._split_heads(a.to_k(nx))).transpose(1, 2)
        v = self._split_heads(a.to_v(nx)).transpose(1, 2)
        cq = a.norm_add_q(self._split_heads(a.add_q_proj(nc))).transpose(1, 2)
        ck = a.norm_add_k(self._split_heads(a.add_k_proj(nc))).transpose(1, 2)
        cv = self._split_heads(a.add_v_proj(nc)).transpose(1, 2)

        # text tokens first, then image tokens (same order as the original)
        Q = self._rope(torch.cat([cq, q], dim=2), cos, sin)
        K = self._rope(torch.cat([ck, k], dim=2), cos, sin)
        V = torch.cat([cv, v], dim=2)

        scores = torch.matmul(Q, K.transpose(2, 3)) * (self.hd ** -0.5) + bias
        o = torch.matmul(torch.softmax(scores, dim=-1), V)
        o = o.transpose(1, 2).reshape(1, -1, self.heads * self.hd)
        oc, ox = o[:, :L], o[:, L:]

        x = x + g_msa * a.to_out[0](ox)
        nx2 = b.norm2(x) * (1 + sc_mlp) + sh_mlp
        x = x + g_mlp * b.ff(nx2)

        if self.pre_only:
            e2 = self.norm_out.linear(st).unsqueeze(1)
            scale, shift = e2.chunk(2, dim=2)
            y = self.norm_out.norm(x) * (1 + scale) + shift
            return self.proj_out(y)

        c = c + c_g_msa * a.to_add_out(oc)
        nc2 = b.norm2_context(c) * (1 + c_sc_mlp) + c_sh_mlp
        c = c + c_g_mlp * b.ff_context(nc2)
        return x, c


def build_cores(dit):
    blocks = list(dit.transformer_blocks)
    cores = []
    for i, blk in enumerate(blocks):
        head = (dit.norm_out, dit.proj_out) if i == len(blocks) - 1 else None
        cores.append(BlockCore(blk, head).eval())
    return cores


@torch.no_grad()
def run_torch_chain(cores, inp):
    x, c = inp["x"], inp["c"]
    rest = (inp["temb"], inp["bias"], inp["cos"], inp["sin"])
    for core in cores[:-1]:
        x, c = core(x, c, *rest)
    return cores[-1](x, c, *rest)


# --------------------------------------------------------------------------- #
# Python-side pre / post processing (history-dependent, cheap)                #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def prep_inputs(dit, sample_list, enc, mask, pooled, timestep, pad_to=None):
    """Returns (dict of graph inputs, meta needed to unpatchify)."""
    temb = dit.time_text_embed(timestep, pooled)
    (hs, _hl, temps, heights, widths, trainable, _m, att, rot) = dit.merge_input(
        [sample_list], enc.shape[1], mask
    )
    x = torch.cat(hs, dim=1)
    n, L = x.shape[1], enc.shape[1]
    allowed = att[0][0, 0]  # [S, S] bool
    freqs = rot[0][0, :, 0]  # [S, 32, 2, 2]
    cos, sin = freqs[..., 0, 0], freqs[..., 1, 0]  # [S, 32]

    if pad_to is not None:
        assert n <= pad_to, f"{n} image tokens > bucket {pad_to}"
        p = pad_to - n
        if p > 0:
            D = x.shape[-1]
            x = torch.cat([x, x.new_zeros(1, p, D)], dim=1)
            S = L + pad_to
            a2 = torch.zeros(S, S, dtype=torch.bool)
            a2[: L + n, : L + n] = allowed
            idx = torch.arange(L + n, S)
            a2[idx, idx] = True  # padding tokens only see themselves
            allowed = a2
            cos = torch.cat([cos, cos.new_ones(p, cos.shape[1])])
            sin = torch.cat([sin, sin.new_zeros(p, sin.shape[1])])

    S = allowed.shape[0]
    bias = torch.zeros(S, S)
    bias[~allowed] = MASK_NEG
    cos64 = cos.repeat_interleave(2, dim=-1)
    sin64 = torch.stack([-sin, sin], dim=-1).reshape(S, -1)
    inp = {
        "x": x.float().contiguous(),
        "c": enc.float().contiguous(),
        "temb": temb.float().contiguous(),
        "bias": bias[None, None].contiguous(),
        "cos": cos64[None, None].float().contiguous(),
        "sin": sin64[None, None].float().contiguous(),
    }
    meta = {"n": n, "temps": temps, "heights": heights, "widths": widths, "trainable": trainable}
    return inp, meta


def postprocess(dit, tokens, meta):
    n = meta["n"]
    return dit.split_output(
        tokens[:, :n], [n], meta["temps"], meta["heights"], meta["widths"], meta["trainable"]
    )[0]


# --- copied (with credit, BSD-3-Clause-Clear) from neodragon/utils/generation_utils.py
def _get_pyramid_latent(x, num_stages):
    out = [x]
    temp, height, width = x.shape[-3], x.shape[-2], x.shape[-1]
    for _ in range(num_stages - 1):
        height //= 2
        width //= 2
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = F.interpolate(x, size=(height, width), mode="bilinear")
        x = rearrange(x, "(b t) c h w -> b c t h w", t=temp)
        out.append(x)
    return list(reversed(out))


def prepare_past_condition_latents(generated, num_stages):
    if len(generated) == 0:
        return [[] for _ in range(num_stages)]
    fpu = generated[0].shape[2]
    unit_index = len(generated)
    pyr = _get_pyramid_latent(torch.cat(generated, dim=2), num_stages)
    past = []
    for stage in range(num_stages):
        stage_input = [pyr[stage][:, :, -fpu:, ...]]
        cur_stage, ptx = stage, 1
        while ptx < unit_index:
            cur_stage = max(cur_stage - 1, 0)
            if cur_stage == 0:
                break
            ptx += 1
            stage_input.append(pyr[cur_stage][:, :, -(ptx * fpu): -((ptx - 1) * fpu), ...])
        if cur_stage == 0 and ptx < unit_index:
            stage_input.append(pyr[0][:, :, : -(ptx * fpu), ...])
        past.append(list(reversed(stage_input)))
    return past


def make_case(unit, stage, seed=1234):
    """A synthetic but shape-exact DiT call: latent frame `unit`, pyramid `stage`."""
    g = torch.Generator().manual_seed(seed + 10 * stage + unit)
    generated = [torch.randn(1, 16, 1, 40, 64, generator=g) * 0.7 for _ in range(unit)]
    past = prepare_past_condition_latents(generated, NUM_STAGES)
    h, w = 40 >> (NUM_STAGES - 1 - stage), 64 >> (NUM_STAGES - 1 - stage)
    cur = torch.randn(1, 16, 1, h, w, generator=g)
    sample = past[stage] + [cur]
    enc = torch.randn(1, TEXT_LEN, 1536, generator=g) * 0.5
    mask = torch.zeros(1, TEXT_LEN, dtype=torch.long)
    mask[:, :32] = 1
    pooled = torch.randn(1, 2048, generator=g)
    t = torch.tensor([800.0 - 300.0 * stage])
    return sample, enc, mask, pooled, t


def rel_err(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / (b.norm() + 1e-12)).item()
