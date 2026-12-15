"""
Static-shape, QNN-friendly decoder core for Hugging Face Llama-family LLMs
(LlamaForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM, MistralForCausalLM).

One decode step = one token. The KV cache lives on the host (numpy) and is passed in/out:

    chunk graph  (layers a..b of the model)
      in : h [1,1,D]   cos [1,1,1,hd]   sin [1,1,1,hd]   mask [1,1,1,C+1]
           past_k_j / past_v_j [1,KVH,C,hd]           for each layer j in the chunk
      out: h_out [1,1,D]   new_k_j / new_v_j [1,KVH,1,hd]

    head graph   in: h [1,1,D]  ->  logits [1,V]        (final RMSNorm + lm_head)

Every tensor is <= 4-D and every shape is fixed (C = context length), which is what the
Hexagon HTP backend wants. The mask is additive: 0 for cache slots < pos and for the new
token (slot C), MASK_NEG for unused slots. Embedding lookup and sampling run on the host.

fp16 safety: RMSNorm pre-scales x by 1/NORM_PRESCALE before squaring, so residual-stream
outliers up to ~16k don't overflow fp16 (x^2 > 65504) on the NPU. Exact in fp32.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_NEG = -1.0e4
NORM_PRESCALE = 64.0


class RMSNorm(nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().float().clone(), requires_grad=False)
        self.eps = float(eps)

    def forward(self, x):
        c = NORM_PRESCALE
        xs = x * (1.0 / c)
        var = xs.pow(2).mean(-1, keepdim=True)
        return xs * torch.rsqrt(var + self.eps / (c * c)) * self.weight


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


class Attention(nn.Module):
    def __init__(self, hf_attn, n_heads, n_kv, head_dim, eps):
        super().__init__()
        self.q, self.k, self.v, self.o = hf_attn.q_proj, hf_attn.k_proj, hf_attn.v_proj, hf_attn.o_proj
        self.H, self.KVH, self.hd = n_heads, n_kv, head_dim
        self.G = n_heads // n_kv
        self.scale = head_dim ** -0.5
        # Qwen3: per-head RMSNorm on q and k before RoPE
        self.q_norm = RMSNorm(hf_attn.q_norm.weight, eps) if hasattr(hf_attn, "q_norm") else None
        self.k_norm = RMSNorm(hf_attn.k_norm.weight, eps) if hasattr(hf_attn, "k_norm") else None

    def forward(self, x, cos, sin, mask, pk, pv):
        H, KVH, hd = self.H, self.KVH, self.hd
        q = self.q(x).view(1, 1, H, hd).transpose(1, 2)     # [1,H,1,hd]
        k = self.k(x).view(1, 1, KVH, hd).transpose(1, 2)   # [1,KVH,1,hd]
        v = self.v(x).view(1, 1, KVH, hd).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        keys = torch.cat([pk, k], dim=2)                      # [1,KVH,C+1,hd]
        vals = torch.cat([pv, v], dim=2)
        # grouped-query attention without repeat_kv: head h uses kv head h // G
        qg = (q * self.scale).reshape(1, KVH, self.G, hd)     # [1,KVH,G,hd]
        s = torch.matmul(qg, keys.transpose(-1, -2)) + mask   # [1,KVH,G,C+1]
        p = torch.softmax(s, dim=-1)
        o = torch.matmul(p, vals).reshape(1, 1, H * hd)
        return self.o(o), k, v


class MLP(nn.Module):
    def __init__(self, hf_mlp):
        super().__init__()
        self.gate, self.up, self.down = hf_mlp.gate_proj, hf_mlp.up_proj, hf_mlp.down_proj

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class DecoderLayer(nn.Module):
    def __init__(self, hf_layer, cfg):
        super().__init__()
        eps = cfg["eps"]
        self.ln1 = RMSNorm(hf_layer.input_layernorm.weight, eps)
        self.ln2 = RMSNorm(hf_layer.post_attention_layernorm.weight, eps)
        self.attn = Attention(hf_layer.self_attn, cfg["heads"], cfg["kv_heads"], cfg["head_dim"], eps)
        self.mlp = MLP(hf_layer.mlp)

    def forward(self, h, cos, sin, mask, pk, pv):
        a, k, v = self.attn(self.ln1(h), cos, sin, mask, pk, pv)
        h = h + a
        h = h + self.mlp(self.ln2(h))
        return h, k, v


class Chunk(nn.Module):
    """A run of consecutive decoder layers = one ONNX graph / one QNN context."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, h, cos, sin, mask, *past):
        outs = []
        for j, layer in enumerate(self.layers):
            h, k, v = layer(h, cos, sin, mask, past[2 * j], past[2 * j + 1])
            outs += [k, v]
        return (h, *outs)


class Head(nn.Module):
    def __init__(self, norm_weight, eps, lm_head_weight):
        super().__init__()
        self.norm = RMSNorm(norm_weight, eps)
        self.lm = nn.Linear(lm_head_weight.shape[1], lm_head_weight.shape[0], bias=False)
        self.lm.weight = nn.Parameter(lm_head_weight.detach().float().clone(), requires_grad=False)

    def forward(self, h):
        return self.lm(self.norm(h)).reshape(1, -1)


def config_from_hf(model):
    """Pull everything the static core needs out of a loaded HF causal LM."""
    c = model.config
    arch = (c.architectures or ["?"])[0]
    inner = model.model
    if not hasattr(inner, "layers"):
        raise SystemExit(f"{arch}: expected model.model.layers (Llama-family) - not supported")
    a0, m0 = inner.layers[0].self_attn, inner.layers[0].mlp
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if not hasattr(a0, n):
            raise SystemExit(f"{arch}: attention has no {n} (fused qkv?) - not supported")
    for n in ("gate_proj", "up_proj", "down_proj"):
        if not hasattr(m0, n):
            raise SystemExit(f"{arch}: MLP has no {n} - not supported")
    if getattr(c, "hidden_act", "silu") != "silu":
        raise SystemExit(f"{arch}: hidden_act {c.hidden_act} - only silu supported")
    heads = c.num_attention_heads
    kv = getattr(c, "num_key_value_heads", None) or heads
    hd = getattr(c, "head_dim", None) or c.hidden_size // heads
    rot = inner.rotary_emb
    inv_freq = rot.inv_freq.detach().float().cpu()
    if inv_freq.numel() * 2 != hd:
        raise SystemExit(f"{arch}: partial rotary embeddings - not supported")
    return {
        "arch": arch,
        "hidden": c.hidden_size,
        "layers": c.num_hidden_layers,
        "heads": heads,
        "kv_heads": kv,
        "head_dim": hd,
        "vocab": model.get_output_embeddings().weight.shape[0],
        "eps": float(c.rms_norm_eps),
        "inv_freq": inv_freq.tolist(),
        "attention_scaling": float(getattr(rot, "attention_scaling", 1.0) or 1.0),
    }


def build(model, cfg, layers_per_chunk):
    hf_layers = model.model.layers
    chunks, spans = [], []
    for a in range(0, len(hf_layers), layers_per_chunk):
        b = min(a + layers_per_chunk, len(hf_layers))
        chunks.append(Chunk([DecoderLayer(hf_layers[i], cfg) for i in range(a, b)]).eval())
        spans.append([a, b])
    head = Head(model.model.norm.weight, cfg["eps"], model.get_output_embeddings().weight).eval()
    return chunks, spans, head


def rope(pos, inv_freq, scaling):
    f = pos * inv_freq
    emb = torch.cat([f, f])
    return ((emb.cos() * scaling).view(1, 1, 1, -1).float(),
            (emb.sin() * scaling).view(1, 1, 1, -1).float())


@torch.no_grad()
def torch_greedy(chunks, spans, head, embed_w, cfg, ctx, ids, n_new):
    """Reference decode with exactly the math that goes into the ONNX graphs."""
    inv = torch.tensor(cfg["inv_freq"])
    KVH, hd = cfg["kv_heads"], cfg["head_dim"]
    kc = [torch.zeros(1, KVH, ctx, hd) for _ in range(cfg["layers"])]
    vc = [torch.zeros(1, KVH, ctx, hd) for _ in range(cfg["layers"])]
    out, logits = list(ids), None
    for pos in range(len(ids) + n_new - 1):
        tok = out[pos]
        h = embed_w[tok].float().view(1, 1, -1)
        cos, sin = rope(float(pos), inv, cfg["attention_scaling"])
        mask = torch.full((1, 1, 1, ctx + 1), MASK_NEG)
        mask[..., :pos] = 0
        mask[..., ctx] = 0
        for ch, (a, b) in zip(chunks, spans):
            past = []
            for l in range(a, b):
                past += [kc[l], vc[l]]
            res = ch(h, cos, sin, mask, *past)
            h = res[0]
            for j, l in enumerate(range(a, b)):
                kc[l][:, :, pos] = res[1 + 2 * j][:, :, 0]
                vc[l][:, :, pos] = res[2 + 2 * j][:, :, 0]
        if pos >= len(ids) - 1:
            logits = head(h)[0]
            out.append(int(logits.argmax()))
    return out[len(ids):], logits
