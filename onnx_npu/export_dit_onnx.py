"""
Export Neodragon's DiT (hybrid / step-distilled) to ONNX, one graph per block.

  python onnx_npu/export_dit_onnx.py

Outputs (onnx_npu/dit_onnx/):
  block_XX.onnx           dynamic image-token length (CPU / GPU EPs)
  block_XX.onnx.data      weights (fp32), shared by all variants of the block
  block_XX_s{0,1,2}.onnx  static per-stage buckets (520 / 760 / 1840 image tokens) for QNN
  case_s{0,1,2}.npz       padded test inputs + torch reference output
"""
import argparse
import io
import json
import os
import time

import numpy as np
import onnx
import torch

from dit_core import (
    HERE,
    INPUT_NAMES,
    NUM_STAGES,
    STAGE_MAX_TOKENS,
    TEXT_LEN,
    build_cores,
    load_dit,
    make_case,
    postprocess,
    prep_inputs,
    rel_err,
    run_torch_chain,
)


def fix_dims(model, n_img):
    S = TEXT_LEN + n_img
    sym = {"N": n_img, "S": S}
    for vi in list(model.graph.input) + list(model.graph.output):
        for d in vi.type.tensor_type.shape.dim:
            if d.dim_param in sym:
                d.dim_value = sym[d.dim_param]
    del model.graph.value_info[:]
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=None, help="local diffusion_transformer_320p folder")
    ap.add_argument("--out", default=os.path.join(HERE, "dit_onnx"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--unit", type=int, default=12, help="latent frame used for test cases (12 = longest)")
    ap.add_argument("--skip_check", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)

    t0 = time.time()
    dit = load_dit(args.model_dir)
    n_params = sum(p.numel() for p in dit.parameters())
    print(f"DiT loaded: {len(dit.transformer_blocks)} blocks, {n_params/1e9:.3f}B params "
          f"({time.time()-t0:.1f}s)", flush=True)
    cores = build_cores(dit)

    # ---- 1. test cases + check the rewritten blocks against the original DiT ----
    for s in range(NUM_STAGES):
        sample, enc, mask, pooled, t = make_case(args.unit, s)
        inp, meta = prep_inputs(dit, sample, enc, mask, pooled, t, pad_to=STAGE_MAX_TOKENS[s])
        tok = run_torch_chain(cores, inp)
        msg = f"stage {s}: image tokens {meta['n']} (bucket {STAGE_MAX_TOKENS[s]})"
        if not args.skip_check:
            tt = time.time()
            ref = dit(sample=[sample], encoder_hidden_states=enc, encoder_attention_mask=mask,
                      pooled_projections=pooled, timestep_ratio=t)[0]
            err = rel_err(postprocess(dit, tok, meta), ref)
            msg += f" | rewritten+padded vs original rel.err = {err:.2e} ({time.time()-tt:.1f}s)"
            if err > 1e-3:
                raise SystemExit(msg + "  <-- MISMATCH, not exporting")
        print(msg, flush=True)
        np.savez(os.path.join(args.out, f"case_s{s}.npz"),
                 **{k: v.numpy() for k, v in inp.items()},
                 ref_tokens=tok[:, : meta["n"]].numpy(), n_valid=np.int64(meta["n"]))

    # ---- 2. export each block ----
    sample, enc, mask, pooled, t = make_case(args.unit, 1)
    inp, _ = prep_inputs(dit, sample, enc, mask, pooled, t, pad_to=STAGE_MAX_TOKENS[1])
    dummy = tuple(inp[k] for k in INPUT_NAMES)
    dyn = {"x": {1: "N"}, "bias": {2: "S", 3: "S"}, "cos": {2: "S"}, "sin": {2: "S"}}

    for i, core in enumerate(cores):
        tt = time.time()
        last = i == len(cores) - 1
        out_names = ["out"] if last else ["x_out", "c_out"]
        dyn_i = dict(dyn, **({"out": {1: "N"}} if last else {"x_out": {1: "N"}}))
        buf = io.BytesIO()
        torch.onnx.export(core, dummy, buf, input_names=INPUT_NAMES, output_names=out_names,
                          dynamic_axes=dyn_i, opset_version=args.opset,
                          do_constant_folding=True, dynamo=False)
        m = onnx.load_from_string(buf.getvalue())
        del buf
        base = os.path.join(args.out, f"block_{i:02d}.onnx")
        data = f"block_{i:02d}.onnx.data"
        if os.path.exists(os.path.join(args.out, data)):
            os.remove(os.path.join(args.out, data))
        onnx.save_model(m, base, save_as_external_data=True, all_tensors_to_one_file=True,
                        location=data, size_threshold=1024)
        del m
        for s in range(NUM_STAGES):
            ms = onnx.load(base, load_external_data=False)
            onnx.save_model(fix_dims(ms, STAGE_MAX_TOKENS[s]),
                            os.path.join(args.out, f"block_{i:02d}_s{s}.onnx"))
        print(f"exported block {i:02d} ({time.time()-tt:.1f}s)", flush=True)

    with open(os.path.join(args.out, "info.json"), "w") as f:
        json.dump({"num_blocks": len(cores), "text_len": TEXT_LEN,
                   "stage_max_tokens": STAGE_MAX_TOKENS, "params": n_params}, f, indent=1)
    print(f"done in {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
