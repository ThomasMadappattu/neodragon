"""
Export a Hugging Face chat LLM to static-shape ONNX graphs for the Snapdragon NPU (QNN HTP).

Run ONCE with the x64 venv that already exported the Neodragon DiT (has torch + transformers + onnx):

    .venv\\Scripts\\python.exe onnx_npu\\llm\\export_llm_onnx.py
    .venv\\Scripts\\python.exe onnx_npu\\llm\\export_llm_onnx.py --model Qwen/Qwen3-1.7B
    .venv\\Scripts\\python.exe onnx_npu\\llm\\export_llm_onnx.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct

Writes onnx_npu/llm/models/<name>/:
    chunk_00.onnx (+ .data) ...   decoder layers, `--layers_per_chunk` per graph, KV cache as I/O
    head.onnx (+ .data)           final RMSNorm + lm_head
    embed.npy                     fp16 token embeddings (memory-mapped at runtime, ~0 RAM)
    tokenizer/                    tokenizer + chat template
    meta.json                     shapes, RoPE table, EOS ids
Before exporting it checks that the static core reproduces Hugging Face's own greedy output.

Disk: fp32 graphs ~4 bytes/param (1.5B model -> ~6 GB) + fp16 QNN contexts later (~3 GB).
After `npu_llm.py compile --prune` only the contexts are kept.
"""
import argparse
import io
import json
import os
import re
import shutil
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm_core as LC  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def slug(model_id):
    return re.sub(r"[^a-z0-9.\-]+", "-", model_id.split("/")[-1].lower()).strip("-")


def eos_ids(model, tok):
    ids = set()
    g = getattr(model, "generation_config", None)
    e = getattr(g, "eos_token_id", None) if g is not None else None
    for x in (e if isinstance(e, (list, tuple)) else [e]):
        if x is not None:
            ids.add(int(x))
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    vocab = tok.get_vocab()
    for t in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>", "<end_of_turn>", "</s>"):
        if t in vocab:
            ids.add(int(vocab[t]))
    return sorted(ids)


def export_graph(module, args, in_names, out_names, path, opset):
    import onnx

    buf = io.BytesIO()
    torch.onnx.export(module, args, buf, input_names=in_names, output_names=out_names,
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    m = onnx.load_from_string(buf.getvalue())
    del buf
    data = os.path.basename(path) + ".data"
    if os.path.exists(os.path.join(os.path.dirname(path), data)):
        os.remove(os.path.join(os.path.dirname(path), data))
    onnx.save_model(m, path, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=data, size_threshold=1024)
    del m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id or local folder")
    ap.add_argument("--name", default=None, help="output folder name (default: from model id)")
    ap.add_argument("--ctx", type=int, default=1280, help="context length C (prompt + reply), static")
    ap.add_argument("--layers_per_chunk", type=int, default=4, help="decoder layers per NPU graph")
    ap.add_argument("--check_tokens", type=int, default=12, help="greedy tokens compared with HF (0=skip)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = args.name or slug(args.model)
    out = args.out or os.path.join(HERE, "models", name)
    os.makedirs(out, exist_ok=True)
    torch.set_grad_enabled(False)
    t0 = time.time()
    print(f"loading {args.model} (fp32, CPU) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                                 attn_implementation="eager",
                                                 low_cpu_mem_usage=True).eval()
    cfg = LC.config_from_hf(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg['arch']}: {n_params/1e9:.2f}B params, {cfg['layers']} layers, D={cfg['hidden']}, "
          f"heads {cfg['heads']}/{cfg['kv_heads']} kv, head_dim {cfg['head_dim']}, vocab {cfg['vocab']} "
          f"({time.time()-t0:.0f}s)", flush=True)
    if cfg["heads"] % cfg["kv_heads"]:
        raise SystemExit("heads not divisible by kv_heads")

    chunks, spans, head = LC.build(model, cfg, args.layers_per_chunk)
    embed_w = model.get_input_embeddings().weight.detach()

    # ---- 1. the static core must reproduce Hugging Face (fp32, CPU)
    if args.check_tokens > 0:
        msgs = [{"role": "user", "content": "Write one short sentence about a sleepy cat."}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False)
        t1 = time.time()
        ref = model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                             max_new_tokens=args.check_tokens, do_sample=False, temperature=None,
                             top_p=None, top_k=None)[0, len(ids):].tolist()
        mine, _ = LC.torch_greedy(chunks, spans, head, embed_w, cfg, args.ctx, ids, len(ref))
        same = sum(a == b for a, b in zip(ref, mine))
        print(f"check vs HF greedy ({time.time()-t1:.0f}s): {same}/{len(ref)} tokens identical", flush=True)
        print(f"  HF  : {tok.decode(ref)!r}\n  core: {tok.decode(mine)!r}", flush=True)
        if same < max(1, len(ref) - 2):
            raise SystemExit("static core does not match Hugging Face - not exporting")

    # ---- 2. export graphs
    C, KVH, hd, D = args.ctx, cfg["kv_heads"], cfg["head_dim"], cfg["hidden"]
    h = torch.zeros(1, 1, D)
    cos, sin = LC.rope(3.0, torch.tensor(cfg["inv_freq"]), cfg["attention_scaling"])
    mask = torch.full((1, 1, 1, C + 1), LC.MASK_NEG)
    mask[..., :3] = 0
    mask[..., C] = 0
    for ci, (ch, (a, b)) in enumerate(zip(chunks, spans)):
        t1 = time.time()
        n = b - a
        past = [torch.zeros(1, KVH, C, hd) for _ in range(2 * n)]
        in_names = ["h", "cos", "sin", "mask"] + [f"past_{kv}_{j}" for j in range(n) for kv in ("k", "v")]
        out_names = ["h_out"] + [f"new_{kv}_{j}" for j in range(n) for kv in ("k", "v")]
        export_graph(ch, (h, cos, sin, mask, *past), in_names, out_names,
                     os.path.join(out, f"chunk_{ci:02d}.onnx"), args.opset)
        print(f"exported chunk_{ci:02d}.onnx (layers {a}-{b-1}, {time.time()-t1:.0f}s)", flush=True)
    export_graph(head, (h,), ["h"], ["logits"], os.path.join(out, "head.onnx"), args.opset)
    print("exported head.onnx", flush=True)

    np.save(os.path.join(out, "embed.npy"), embed_w.half().numpy())
    tdir = os.path.join(out, "tokenizer")
    shutil.rmtree(tdir, ignore_errors=True)
    tok.save_pretrained(tdir)
    meta = dict(cfg, model_id=args.model, ctx=C, mask_neg=LC.MASK_NEG, spans=spans,
                eos_ids=eos_ids(model, tok), params=n_params, layers_per_chunk=args.layers_per_chunk)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"done in {time.time()-t0:.0f}s -> {out}")
    print("next: .venv-qnn\\Scripts\\python.exe onnx_npu\\llm\\npu_llm.py compile --model " + name)


if __name__ == "__main__":
    main()
