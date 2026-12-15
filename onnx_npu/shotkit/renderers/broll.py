"""
Neodragon b-roll: {"type": "broll", "prompt": "a pot of rice gently steaming",
                   "loop": "boomerang" | "slowmo", "first_frame": "photos/pot.png", "seed": 7}

Clips are cached by prompt in shotkit/cache/broll/, so "oil shimmering in a pan" is rendered
once (~10 min) and reused by every episode. The style's broll_suffix is appended to the prompt.
--placeholder makes a fast stand-in clip instead (for testing the pipeline).
"""
import os
import subprocess
import sys
import time

from renderers import renderer
from renderers.common import CH

SHOTKIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX_NPU = os.path.dirname(SHOTKIT)
REPO = os.path.dirname(ONNX_NPU)
GEN_VIDEO = os.path.join(ONNX_NPU, "gen_video.py")


def neodragon_clip(prompt, ctx, seed, first_frame=None):
    key = ctx.key(prompt, seed, first_frame, bool(ctx.opts.get("placeholder")))
    d = os.path.join(ctx.cache, "broll", key)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, "clip_npu.mp4")
    if os.path.exists(out):
        ctx.log(f"  broll: cached ({prompt[:60]})")
        return out
    with open(os.path.join(d, "prompt.txt"), "w", encoding="utf-8") as f:
        f.write(prompt + "\n")
    if ctx.opts.get("placeholder"):
        CH.placeholder_clip(out, prompt[:60], seed=seed, first_frame=first_frame)
        return out
    cmd = [sys.executable, GEN_VIDEO, "--dit", "npu", "--name", "clip", "--prompt", prompt,
           "--seed", str(seed), "--out_dir", d]
    if first_frame:
        cmd += ["--first_frame", first_frame, "--fit", "crop"]
    if ctx.opts.get("no_safety"):
        cmd.append("--no_safety")
    log = os.path.join(d, "gen_video.log")
    ctx.log(f"  broll: Neodragon '{prompt[:60]}' ... (~10 min, log {log})")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO)  # own process -> RAM freed
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"Neodragon failed (exit {r.returncode}); see {log}")
    ctx.log(f"  broll: done in {(time.time() - t0) / 60:.1f} min")
    return out


@renderer("broll", required=("prompt",))
def render_broll(shot, ctx):
    W, H = ctx.size
    prompt = shot["prompt"].strip().rstrip(".")
    suffix = ctx.style.get("broll_suffix")
    if suffix and not shot.get("raw_prompt"):
        prompt = f"{prompt}, {suffix}"
    seed = int(shot.get("seed", ctx.opts.get("seed", 0)))
    ff = ctx.path(shot["first_frame"]) if shot.get("first_frame") else None
    clip = neodragon_clip(prompt, ctx, seed, ff)

    tag = f"broll_{ctx.key(shot, ctx.size, ctx.D)}"
    base = os.path.join(ctx.work, f"{tag}_base.mp4")
    if shot.get("loop", "boomerang") == "boomerang":
        b = CH.boomerang(clip, os.path.join(ctx.work, f"{tag}_boom.mp4"))
        CH.fit_duration(b, base, ctx.D, "loop")
    else:
        CH.fit_duration(clip, base, ctx.D, "slow", float(shot.get("max_slow", 2.0)))
    out = os.path.join(ctx.work, f"{tag}.mp4")
    if ctx.layout == "shorts":  # 16:10 clip on a blurred, darkened copy of itself
        vf = (f"split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
              f"boxblur=30:3,eq=brightness=-0.12:saturation=0.8[bg];[b]scale={W}:-2:flags=lanczos[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2-140,setsar=1,fps={ctx.fps},format=yuv420p")
        CH.ff("-i", base, "-filter_complex", vf, "-t", f"{ctx.D:.3f}", *CH.X264, out)
    else:
        vf = (f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1,"
              f"fps={ctx.fps},format=yuv420p")
        CH.ff("-i", base, "-vf", vf, "-t", f"{ctx.D:.3f}", *CH.X264, out)
    return out
