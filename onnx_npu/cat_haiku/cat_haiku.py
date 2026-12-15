#!/usr/bin/env python
"""
Cat Haiku generator — a 15-second toon cat video for one haiku, made on a Snapdragon X laptop.

  local LLM (OpenAI-compatible: Ollama / LM Studio / llama.cpp)  ->  haiku + 3 shot prompts + mood
  Neodragon (gen_video.py, DiT on NPU + CPU)                     ->  one or two 2-second clips per line
  ffmpeg                                                         ->  extend each shot to ~5.3 s:
        boomerang  forward+reverse seamless loop   (blinking, breathing, tail swish, swaying)
        slowmo     motion-interpolated slow-down   (a falling petal, a yawn)
        chain      clip 2 continues from clip 1's last frame (slow walk, drifting clouds)
                                                                 ->  haiku line overlays, cross-fades, title
  numpy synth (ambient.py)                                       ->  procedural ambient music + purr

Every step is cached in the episode folder, so a crashed or interrupted run resumes where it stopped.

Examples (run from the neodragon folder with the .venv-qnn Python):
  python onnx_npu/cat_haiku/cat_haiku.py --theme "first snow"
  python onnx_npu/cat_haiku/cat_haiku.py --theme autumn --layout shorts --cat_image C:/cats/miso.png
  python onnx_npu/cat_haiku/cat_haiku.py --haiku "plum petals drifting / a striped cat dreams in the sun / whiskers twitch, then still"
  python onnx_npu/cat_haiku/cat_haiku.py --dry_run          # plan + music + text cards only (seconds)
  python onnx_npu/cat_haiku/cat_haiku.py --placeholder      # full pipeline with fake clips (minutes)
  python onnx_npu/cat_haiku/cat_haiku.py --episode onnx_npu/cat_haiku/episodes/<folder>   # resume
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX_NPU = os.path.dirname(HERE)
REPO = os.path.dirname(ONNX_NPU)
GEN_VIDEO = os.path.join(ONNX_NPU, "gen_video.py")
sys.path.insert(0, HERE)

import ambient  # noqa: E402
import compose  # noqa: E402
import haiku_llm  # noqa: E402

STYLE = ("cute 3D animated movie style, toon cat, soft warm lighting, simple background, "
         "static camera, gentle slow motion")
DEFAULT_CAT = "a fluffy orange tabby cat with big green eyes"
MIN_PER_CLIP = {"image": 8, "ssd1b": 12}  # rough minutes per Neodragon clip on Snapdragon X


class Log:
    def __init__(self):
        self.path = None
        self.buf = []

    def attach(self, path):
        self.path = path
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(self.buf) + ("\n" if self.buf else ""))
        self.buf = []

    def __call__(self, *msg):
        line = f"[{datetime.datetime.now():%H:%M:%S}] " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        else:
            self.buf.append(line)


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "cat-haiku"


def make_prompt(shot, cat):
    p = shot["prompt"].rstrip(" .")
    if cat:
        p += f". The cat is {cat}"
    return f"{p}. {STYLE}"


def parse_haiku_arg(args):
    if args.haiku_file:
        lines = [l.strip() for l in open(args.haiku_file, encoding="utf-8") if l.strip()]
    elif args.haiku:
        lines = [l.strip() for l in re.split(r"\s*/\s*|\n", args.haiku) if l.strip()]
    else:
        return None
    if len(lines) != 3:
        sys.exit(f"a haiku needs exactly 3 lines, got {len(lines)}: {lines}")
    return lines


def clip_plan(plan, max_clips):
    """How many Neodragon clips per shot: chain shots get 2 while the budget allows."""
    counts = [1] * len(plan["shots"])
    budget = max_clips - len(counts)
    for i, s in enumerate(plan["shots"]):
        if s["loop"] == "chain":
            if budget > 0:
                counts[i], budget = 2, budget - 1
            else:
                s["loop"] = "slowmo"  # not enough budget: stretch one clip instead
    return counts


def gen_clip(args, ep, name, prompt, first_frame, seed, log):
    clips_dir = os.path.join(ep, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    out = os.path.join(clips_dir, f"{name}_npu.mp4")
    if os.path.exists(out):
        log(f"  {name}: cached")
        return out
    if args.placeholder:
        compose.placeholder_clip(out, f"{name}: {prompt[:50]}", seed=seed, first_frame=first_frame)
        log(f"  {name}: placeholder clip")
        return out
    cmd = [sys.executable, GEN_VIDEO, "--dit", "npu", "--name", name, "--prompt", prompt,
           "--seed", str(seed), "--out_dir", clips_dir]
    if first_frame:
        cmd += ["--first_frame", first_frame, "--fit", args.fit]
    if args.no_safety:
        cmd.append("--no_safety")
    logfile = os.path.join(ep, "logs", f"{name}.log")
    log(f"  {name}: Neodragon ({'your image' if first_frame else 'SSD-1B first frame'}) ... log: {logfile}")
    t0 = time.time()
    with open(logfile, "w", encoding="utf-8") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f"Neodragon failed for {name} (exit {r.returncode}); see {logfile}")
    log(f"  {name}: done in {(time.time() - t0) / 60:.1f} min")
    return out


def write_description(ep, plan, slug):
    tags = "#cathaiku #haiku #cats #catanimation #poetry #shorts"
    text = (f"{plan['title']} — Cat Haiku\n\n" + "\n".join(plan["haiku"]) + "\n\n"
            "Original haiku. Animated with AI (Neodragon video model, run locally on a laptop); "
            "procedurally generated ambient music.\n\n" + tags + "\n")
    with open(os.path.join(ep, "youtube_description.txt"), "w", encoding="utf-8") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("content")
    g.add_argument("--theme", default=None, help='season / theme, e.g. "first snow", "summer rain"')
    g.add_argument("--haiku", default=None, help='your own haiku: "line one / line two / line three"')
    g.add_argument("--haiku_file", default=None, help="text file with your 3-line haiku")
    g.add_argument("--cat", default=DEFAULT_CAT, help="cat description added to every shot prompt")
    g.add_argument("--cat_image", action="append", default=[],
                   help="first-frame image(s) of YOUR cat, used per shot in order (repeat flag); "
                        "strongly recommended for a consistent character")
    g.add_argument("--first_frames", default="generate", choices=["generate", "reuse"],
                   help="without --cat_image: generate a first frame per shot (SSD-1B), or reuse "
                        "shot 1's first frame for all shots (same cat, same setting)")
    g = ap.add_argument_group("video")
    g.add_argument("--duration", type=float, default=15.0)
    g.add_argument("--xfade", type=float, default=0.6, help="cross-fade between shots (s)")
    g.add_argument("--layout", default="landscape", choices=sorted(compose.LAYOUTS))
    g.add_argument("--max_clips", type=int, default=4, help="Neodragon clips per episode (3-6)")
    g.add_argument("--max_slow", type=float, default=2.0, help="max slow-down for slowmo/chain shots")
    g.add_argument("--fit", default="crop", choices=["crop", "pad"], help="how --cat_image fits 16:10")
    g.add_argument("--no_safety", action="store_true")
    g = ap.add_argument_group("LLM (OpenAI-compatible)")
    g.add_argument("--llm_url", default=os.environ.get("CAT_HAIKU_LLM_URL", "npu"),
                   help='"npu" (Snapdragon NPU worker, default), "cpu-onnx", or an OpenAI-compatible URL '
                        'such as http://localhost:11434/v1 (Ollama)')
    g.add_argument("--llm_model", default=os.environ.get("CAT_HAIKU_LLM_MODEL"),
                   help="npu: folder under onnx_npu/llm/models (default qwen2.5-1.5b-instruct); "
                        "server: model name (default llama3.2)")
    g.add_argument("--llm_key", default=os.environ.get("CAT_HAIKU_LLM_KEY"))
    g = ap.add_argument_group("run")
    g.add_argument("--episode", default=None, help="resume / re-render an existing episode folder")
    g.add_argument("--out", default=os.path.join(HERE, "episodes"))
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--dry_run", action="store_true", help="plan + music + text cards only")
    g.add_argument("--placeholder", action="store_true", help="fake clips instead of Neodragon (test)")
    g.add_argument("--rerender", action="store_true", help="redo the ffmpeg stages (keeps clips)")
    args = ap.parse_args()
    log = Log()

    # ---------------------------------------------------------------- 1. plan (cached)
    if args.episode:
        ep = os.path.abspath(args.episode)
        plan = json.load(open(os.path.join(ep, "plan.json"), encoding="utf-8"))
        log(f"resuming {ep}")
    else:
        mine = parse_haiku_arg(args)
        plan, source = haiku_llm.plan_haiku(args.theme, args.cat, mine, args.llm_url, args.llm_model,
                                            args.llm_key, seed=args.seed, log=log)
        plan["source"] = source
        plan["seed"] = args.seed if args.seed is not None else \
            int(hashlib.md5(" ".join(plan["haiku"]).encode()).hexdigest()[:6], 16)
        plan["settings"] = {k: getattr(args, k) for k in
                            ("cat", "cat_image", "first_frames", "duration", "xfade", "layout",
                             "max_clips", "max_slow", "fit")}
        ep = os.path.join(args.out, f"{datetime.datetime.now():%Y%m%d-%H%M}_{slugify(plan['title'])}")
        os.makedirs(ep, exist_ok=True)
    for d in ("logs", "clips", "work"):
        os.makedirs(os.path.join(ep, d), exist_ok=True)
    log.attach(os.path.join(ep, "logs", "cat_haiku.log"))
    S = plan["settings"]
    counts = clip_plan(plan, S["max_clips"])
    plan["clip_counts"] = counts
    with open(os.path.join(ep, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=1, ensure_ascii=False)

    n = len(plan["shots"])
    total, T = S["duration"], S["xfade"]
    D = (total + (n - 1) * T) / n
    seed = plan["seed"]
    slug = slugify(plan["title"])
    log(f"'{plan['title']}' ({plan.get('source')})")
    for line, s, c in zip(plan["haiku"], plan["shots"], counts):
        log(f"  {line:38s} | {s['loop']:9s} x{c} | {s['prompt'][:80]}")
    log(f"  mood: {plan['mood']}")
    use_img = bool(S["cat_image"])
    est = sum(counts) * MIN_PER_CLIP["image" if use_img or S["first_frames"] == "reuse" else "ssd1b"]
    log(f"{sum(counts)} Neodragon clips, shot length {D:.2f}s, total {total:.1f}s "
        f"(estimated {est}-{est + 10} min on Snapdragon X{'; placeholder mode' if args.placeholder else ''})")

    # ---------------------------------------------------------------- 2. music + text cards
    music = os.path.join(ep, "music.wav")
    if not os.path.exists(music) or args.rerender:
        m = plan["mood"]
        ambient.render_ambient(music, duration=total, key=m["key"], scale=m["scale"], tempo=m["tempo"],
                               brightness=m["brightness"], purr=m["purr"], seed=seed)
        log(f"music: {music}")
    work = os.path.join(ep, "work")
    layout = S["layout"]
    cards = [compose.line_card(os.path.join(work, f"line{i}_{layout}.png"), layout, l)
             for i, l in enumerate(plan["haiku"])]
    title_png = compose.title_card(os.path.join(work, f"title_{layout}.png"), layout, plan["title"])
    write_description(ep, plan, slug)
    if args.dry_run:
        log(f"dry run done: {ep}")
        return

    # ---------------------------------------------------------------- 3. Neodragon clips
    shot_clips = []
    first_of_shot0 = None
    for i, (shot, cnt) in enumerate(zip(plan["shots"], counts)):
        prompt = make_prompt(shot, S["cat"])
        if use_img:
            ff = S["cat_image"][i % len(S["cat_image"])]
        elif S["first_frames"] == "reuse" and i > 0:
            ff = first_of_shot0
        else:
            ff = None
        clips = []
        for j in range(cnt):
            name = f"s{i}c{j}"
            src_ff = ff if j == 0 else os.path.join(ep, "clips", f"s{i}c{j - 1}_npu_last_frame.png")
            clips.append(gen_clip(args, ep, name, prompt, src_ff, seed + 100 * i + j, log))
        if i == 0:
            cand = os.path.join(ep, "clips", "s0c0_npu_first_frame.png")
            first_of_shot0 = cand if os.path.exists(cand) else None
        shot_clips.append(clips)

    # ---------------------------------------------------------------- 4. compose
    rendered = []
    for i, (shot, clips) in enumerate(zip(plan["shots"], shot_clips)):
        dst = os.path.join(work, f"shot{i}_{layout}.mp4")
        if not os.path.exists(dst) or args.rerender:
            base = compose.build_shot_base(shot["loop"], clips, D, work, f"shot{i}", S["max_slow"])
            compose.render_shot(base, cards[i], dst, D, layout)
            log(f"shot {i}: {shot['loop']} -> {D:.2f}s")
        rendered.append(dst)
    joined = compose.crossfade(rendered, os.path.join(work, f"joined_{layout}.mp4"), D, T)
    final = os.path.join(ep, f"{slug}_{layout}.mp4")
    compose.finalize(joined, title_png, music, final, total)
    log(f"DONE: {final}")
    log(f"YouTube text: {os.path.join(ep, 'youtube_description.txt')}")


if __name__ == "__main__":
    main()
