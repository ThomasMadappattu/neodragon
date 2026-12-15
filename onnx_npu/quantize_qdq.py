"""
Quantize the exported Neodragon DiT blocks to QDQ w8a16 (int8 weights, uint16 activations)
for the Hexagon NPU, using ONNX Runtime's QNN quantization recipe.

  python onnx_npu/quantize_qdq.py --tag q8c --per_channel
  python onnx_npu/quantize_qdq.py --tag q8t

Calibration data = the real per-block inputs, produced by running the fp32 chain on CPU
(one block in memory at a time) for the stage-0 and stage-1 test cases.

Outputs: dit_onnx/block_XX_<tag>.onnx (+ .data) and static block_XX_<tag>_s{0,1,2}.onnx
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config

HERE = os.path.dirname(os.path.abspath(__file__))
IN_NAMES = ["x", "c", "temb", "bias", "cos", "sin"]


class ListReader(CalibrationDataReader):
    def __init__(self, feeds):
        self.feeds = feeds
        self.i = 0

    def get_next(self):
        if self.i >= len(self.feeds):
            return None
        self.i += 1
        return self.feeds[self.i - 1]

    def rewind(self):
        self.i = 0


def fix_dims(model, n_img, text_len):
    sym = {"N": n_img, "S": text_len + n_img}
    for vi in list(model.graph.input) + list(model.graph.output):
        for d in vi.type.tensor_type.shape.dim:
            if d.dim_param in sym:
                d.dim_value = sym[d.dim_param]
    del model.graph.value_info[:]
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "dit_onnx"))
    ap.add_argument("--tag", default="q8c")
    ap.add_argument("--per_channel", action="store_true")
    ap.add_argument("--act", default="QUInt16", choices=["QUInt16", "QUInt8"])
    ap.add_argument("--cases", default="0,1")
    ap.add_argument("--mask_neg", type=float, default=-1000.0)
    args = ap.parse_args()

    info = json.load(open(os.path.join(args.dir, "info.json")))
    nb, text_len = info["num_blocks"], info["text_len"]
    buckets = {int(k): v for k, v in info["stage_max_tokens"].items()}

    # ---- 1. per-block calibration inputs from the fp32 chain ----
    t0 = time.time()
    block_feeds = [[] for _ in range(nb)]
    for s in [int(v) for v in args.cases.split(",")]:
        case = np.load(os.path.join(args.dir, f"case_s{s}.npz"))
        f = {k: case[k].astype(np.float32) for k in IN_NAMES}
        f["bias"] = np.maximum(f["bias"], np.float32(args.mask_neg))
        x, c = f["x"], f["c"]
        for i in range(nb):
            feed = {**f, "x": x, "c": c}
            block_feeds[i].append(feed)
            if i < nb - 1:
                so = ort.SessionOptions()
                so.enable_cpu_mem_arena = False
                sess = ort.InferenceSession(os.path.join(args.dir, f"block_{i:02d}.onnx"), so,
                                            providers=["CPUExecutionProvider"])
                x, c = sess.run(None, feed)
                del sess
                gc.collect()
        print(f"calibration inputs for case s{s} ready ({time.time()-t0:.0f}s)", flush=True)

    # ---- 2. quantize each block ----
    act = getattr(QuantType, args.act)
    for i in range(nb):
        out = os.path.join(args.dir, f"block_{i:02d}_{args.tag}.onnx")
        statics = [os.path.join(args.dir, f"block_{i:02d}_{args.tag}_s{s}.onnx") for s in buckets]
        if all(os.path.exists(p) for p in statics):
            print(f"block {i:02d}: already quantized", flush=True)
            continue
        tt = time.time()
        src = os.path.join(args.dir, f"block_{i:02d}.onnx")
        tmp = out.replace(".onnx", ".tmp.onnx")
        cfg = get_qnn_qdq_config(src, ListReader(block_feeds[i]), activation_type=act,
                                 weight_type=QuantType.QUInt8, per_channel=args.per_channel)
        quantize(src, tmp, cfg)
        m = onnx.load(tmp)
        data = os.path.basename(out) + ".data"
        if os.path.exists(os.path.join(args.dir, data)):
            os.remove(os.path.join(args.dir, data))
        onnx.save_model(m, out, save_as_external_data=True, all_tensors_to_one_file=True,
                        location=data, size_threshold=1024)
        del m
        os.remove(tmp)
        for s, n in buckets.items():
            ms = onnx.load(out, load_external_data=False)
            onnx.save_model(fix_dims(ms, n, text_len),
                            os.path.join(args.dir, f"block_{i:02d}_{args.tag}_s{s}.onnx"))
        block_feeds[i] = None
        gc.collect()
        print(f"block {i:02d}: quantized ({args.tag}, w8a{16 if args.act == 'QUInt16' else 8}, "
              f"per_channel={args.per_channel}) in {time.time()-tt:.0f}s", flush=True)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
