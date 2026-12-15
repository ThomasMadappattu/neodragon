"""
Benchmark the exported Neodragon DiT with ONNX Runtime on CPU, Hexagon NPU (QNN HTP)
or Adreno GPU (QNN GPU).

  python onnx_npu/bench_dit_ort.py --ep cpu
  python onnx_npu/bench_dit_ort.py --ep qnn                    # fp32 graph run as fp16 on the HTP
  python onnx_npu/bench_dit_ort.py --ep qnn --variant q8c      # int8-weight / int16-act QDQ graph
  python onnx_npu/bench_dit_ort.py --ep qnn_gpu --stages 0

Memory-friendly: blocks are loaded, timed and released one at a time (peak RAM = one
block), and the DiT-call time is the sum of the per-block best times. The block outputs
are chained, so the final accuracy check covers the whole 18-block stack.

QNN compiles each block once and caches it next to the model (*_qnn_ctx.onnx + .bin).
Results are appended to onnx_npu/logs/results.jsonl.
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
IN_NAMES = ["x", "c", "temb", "bias", "cos", "sin"]

QNN = {"plugin": False, "devices": {}, "dir": None, "opts": {}}
QNN_OPTION_SETS = {
    "qnn": [
        {"enable_htp_fp16_precision": "1", "htp_performance_mode": "burst",
         "htp_graph_finalization_optimization_mode": "3"},
        {"enable_htp_fp16_precision": "1"},
        {},
    ],
    "qnn_gpu": [{}],
}
BACKEND_DLL = {"qnn": "QnnHtp.dll", "qnn_gpu": "QnnGpu.dll"}
CTX_SUFFIX = {"qnn": "_qnn_ctx.onnx", "qnn_gpu": "_qnngpu_ctx.onnx"}


def setup_qnn():
    try:
        import onnxruntime_qnn as qnn_ep
    except ImportError:
        raise SystemExit("onnxruntime-qnn (plugin, >=2.0) not installed in this Python")
    print(f"QNN EP plugin {getattr(qnn_ep, '__version__', '?')}")
    ort.register_execution_provider_library("QNNExecutionProvider", qnn_ep.get_library_path())
    devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
    for d in devs:
        print(f"  QNN device: {d.device.type} {dict(d.device.metadata)}")
    QNN["devices"]["qnn"] = [d for d in devs if "NPU" in str(d.device.type)]
    QNN["devices"]["qnn_gpu"] = [d for d in devs if "GPU" in str(d.device.type)]
    QNN["dir"] = os.path.dirname(qnn_ep.get_qnn_htp_path())
    QNN["plugin"] = True


def make_session(path, ep, threads, allow_fallback):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if threads:
        so.intra_op_num_threads = threads
    if ep == "cpu":
        so.enable_cpu_mem_arena = False
        return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]), "cpu"

    if not QNN["devices"].get(ep):
        raise RuntimeError(f"no QNN device for {ep}")
    ctx = path.replace(".onnx", CTX_SUFFIX[ep])
    cached = os.path.exists(ctx)
    sets = [QNN["opts"][ep]] if ep in QNN["opts"] else QNN_OPTION_SETS[ep]
    last = None
    for extra in sets:
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if not cached:
            so.add_session_config_entry("ep.context_enable", "1")
            so.add_session_config_entry("ep.context_file_path", ctx)
            so.add_session_config_entry("ep.context_embed_mode", "0")
        if not allow_fallback:
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        opts = {"backend_path": os.path.join(QNN["dir"], BACKEND_DLL[ep]), **extra}
        try:
            so.add_provider_for_devices(QNN["devices"][ep], opts)
            sess = ort.InferenceSession(ctx if cached else path, sess_options=so)
            if ep not in QNN["opts"]:
                QNN["opts"][ep] = extra
                print(f"  {ep} provider options: {opts}", flush=True)
            return sess, "cached" if cached else "compiled"
        except Exception as e:  # noqa: BLE001
            last = e
            if ep not in QNN["opts"]:
                print(f"  options {extra} rejected: {str(e).splitlines()[0][:400]}", flush=True)
    raise last


def load_case(dirpath, s, mask_neg):
    case = np.load(os.path.join(dirpath, f"case_s{s}.npz"))
    feeds = {k: case[k].astype(np.float32) for k in IN_NAMES}
    if mask_neg is not None:
        feeds["bias"] = np.maximum(feeds["bias"], np.float32(mask_neg))
    return feeds, case["ref_tokens"].astype(np.float64), int(case["n_valid"])


def bench_stage(args, nb, s, run_opts):
    feeds, ref, n = load_case(args.dir, s, args.mask_neg)
    rest = {k: feeds[k] for k in ("temb", "bias", "cos", "sin")}
    x, c = feeds["x"], feeds["c"]
    suffix = f"_{args.variant}" if args.variant != "fp" else ""
    per_block, hows, load_total = [], set(), 0.0
    for i in range(nb):
        path = os.path.join(args.dir, f"block_{i:02d}{suffix}_s{s}.onnx")
        t0 = time.time()
        sess, how = make_session(path, args.ep, args.threads, args.allow_fallback)
        load_s = time.time() - t0
        load_total += load_s
        hows.add(how)
        feed = {"x": x, "c": c, **rest}
        out = sess.run(None, feed, run_opts)  # warm-up
        ts = []
        for _ in range(args.runs):
            t = time.perf_counter()
            out = sess.run(None, feed, run_opts)
            ts.append(time.perf_counter() - t)
        per_block.append(min(ts))
        if i < nb - 1:
            x, c = out
        else:
            y = out[0]
        del sess, out
        gc.collect()
        print(f"  stage {s} block {i:02d}: {how:8s} load {load_s:5.1f}s | run {min(ts)*1000:7.1f} ms",
              flush=True)
    got = y[:, :n].astype(np.float64)
    err = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
    finite = bool(np.isfinite(got).all())
    total = float(sum(per_block))
    print(f"[{args.ep}/{args.variant} stage {s}] tokens 128+{feeds['x'].shape[1]} | DiT call "
          f"{total*1000:.0f} ms | rel.err vs torch fp32 {err:.3e} | finite={finite} | "
          f"load/compile {load_total:.0f}s | {sorted(hows)}", flush=True)
    rec = {"ep": args.ep, "variant": args.variant, "stage": s, "ms": total * 1000,
           "rel_err": err, "finite": finite, "load_s": load_total,
           "per_block_ms": [p * 1000 for p in per_block], "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "threads": args.threads, "mask_neg": args.mask_neg}
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "results.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", choices=["cpu", "qnn", "qnn_gpu"], default="cpu")
    ap.add_argument("--variant", default="fp", help="fp | q8c | q8t ...")
    ap.add_argument("--dir", default=os.path.join(HERE, "dit_onnx"))
    ap.add_argument("--stages", default="0,1,2")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--mask_neg", type=float, default=None,
                    help="clamp the attention-mask bias (quantized graphs were calibrated with -1000)")
    ap.add_argument("--allow_fallback", action="store_true")
    args = ap.parse_args()
    if args.variant.startswith("q") and args.mask_neg is None:
        args.mask_neg = -1000.0

    info = json.load(open(os.path.join(args.dir, "info.json")))
    nb = info["num_blocks"]
    print(f"onnxruntime {ort.__version__} | ep={args.ep} variant={args.variant} | {nb} blocks",
          flush=True)
    run_opts = ort.RunOptions()
    if args.ep != "cpu":
        setup_qnn()
        run_opts.add_run_config_entry("qnn.perf_mode", "burst")

    results = {}
    for s in [int(v) for v in args.stages.split(",")]:
        try:
            results[s] = bench_stage(args, nb, s, run_opts)
        except Exception as e:  # noqa: BLE001
            print(f"[{args.ep}/{args.variant} stage {s}] FAILED: {str(e)[:1500]}", flush=True)
            with open(os.path.join(LOGS, "results.jsonl"), "a") as f:
                f.write(json.dumps({"ep": args.ep, "variant": args.variant, "stage": s,
                                    "error": str(e)[:500]}) + "\n")
        gc.collect()

    if len(results) == 3:
        per_frame = sum(results.values())
        print(f"\nDiT per latent frame (3 pyramid stages x 1 step): {per_frame:.2f}s")
        print(f"DiT for a 49-frame clip (12 generated latent frames): ~{12*per_frame:.1f}s")


if __name__ == "__main__":
    main()
