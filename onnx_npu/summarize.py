"""Collect onnx_npu/logs/results.jsonl into logs/SUMMARY.md (latest result per ep/variant/stage)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
LABEL = {
    ("cpu", "fp"): "CPU fp32 (ORT, native ARM64)",
    ("qnn", "fp"): "Hexagon NPU fp16",
    ("qnn", "q8c"): "Hexagon NPU w8a16 per-channel",
    ("qnn", "q8t"): "Hexagon NPU w8a16 per-tensor",
    ("qnn_gpu", "fp"): "Adreno GPU (QNN) fp32/fp16",
}


def main():
    latest = {}
    with open(os.path.join(LOGS, "results.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            latest[(r["ep"], r["variant"], r["stage"])] = r
    # composite row: NPU fp16 with the chunked-attention stage-2 graph (variant "c")
    if ("qnn", "c", 2) in latest and "error" not in latest[("qnn", "c", 2)]:
        for s in (0, 1):
            if ("qnn", "fp", s) in latest:
                latest[("qnn", "fp+c", s)] = latest[("qnn", "fp", s)]
        latest[("qnn", "fp+c", 2)] = latest[("qnn", "c", 2)]
    LABEL[("qnn", "fp+c")] = "**Hexagon NPU fp16 (stage 2 chunked) — best**"
    LABEL[("qnn", "c")] = "Hexagon NPU fp16, chunked attention"
    keys = sorted({(e, v) for e, v, _ in latest})
    lines = ["# Neodragon DiT on Snapdragon X — measured",
             "",
             "One DiT call = 18 transformer blocks, 1 denoising step, 128 text tokens + image tokens "
             "(stage 0: 520, stage 1: 760, stage 2: 1840 — the longest case, last latent frame).",
             "Clip estimate = 6 generated latent frames (49 frames = 7 latents, 8x temporal compression) x (stage0 + stage1 + stage2); DiT only "
             "(text encoders, SSD-1B first frame and VAE decode not included).",
             "",
             "| Backend | stage 0 | stage 1 | stage 2 | DiT per 49-frame clip | rel. error vs fp32 (s0/s1/s2) |",
             "|---|---|---|---|---|---|"]
    for e, v in keys:
        cells, errs, tot, ok = [], [], 0.0, True
        for s in range(3):
            r = latest.get((e, v, s))
            if r is None:
                cells.append("—"); errs.append("—"); ok = False
            elif "error" in r:
                cells.append("failed"); errs.append("—"); ok = False
            else:
                cells.append(f"{r['ms']/1000:.2f} s")
                errs.append(f"{r['rel_err']:.1e}" + ("" if r.get("finite", True) else " (NaN)"))
                tot += r["ms"] / 1000
        clip = f"{6*tot:.0f} s" if ok else "—"
        lines.append(f"| {LABEL.get((e, v), e + '/' + v)} | " + " | ".join(cells) +
                     f" | {clip} | {' / '.join(errs)} |")
    errors = [r for r in latest.values() if "error" in r]
    if errors:
        lines += ["", "## Failures", ""]
        for r in errors:
            lines.append(f"- {r['ep']}/{r['variant']} stage {r['stage']}: `{r['error'][:300]}`")
    out = "\n".join(lines) + "\n"
    with open(os.path.join(LOGS, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
