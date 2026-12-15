"""
Plan -> finished video.

Order (one heavy thing at a time, each in its own process where it matters for RAM):
  1. narration for every scene (TTS)     -> scene lengths come from the voice
  2. pictures for every scene (renderers; Neodragon b-roll runs as a child process per clip)
  3. captions + badge on each scene
  4. cross-fades, narration track, ducked music, captions.srt, final mux
"""
import os
import time

import audio as A
from overlays import badge_png, caption_chunks, caption_png
from plan import LAYOUTS
from renderers import Ctx, render
from renderers.common import CH

PAD_IN = 0.45     # silence before the voice in each scene
PAD_OUT = 0.70    # silence after the voice (must exceed the cross-fade)
XFADE = 0.35


def timings(plan, voice_secs):
    D = []
    for sc, v in zip(plan["scenes"], voice_secs):
        d = (PAD_IN + v + PAD_OUT) if v > 0 else 0
        D.append(round(max(d + float(sc.get("hold", 0)), float(sc.get("min_seconds", 0)), 1.5), 3))
    starts, t = [], 0.0
    for d in D:
        starts.append(t)
        t += d - XFADE
    total = starts[-1] + D[-1]
    return D, starts, total


def overlay_scene(base, sc, D, voice_len, ctx, tag):
    """Burn timed caption chunks + badge into one scene. Returns (path, [(t0, t1, text)] scene-relative)."""
    W, H = ctx.size
    pngs, cues = [], []
    if sc["say"] and voice_len > 0:
        chunks = caption_chunks(sc["say"], 70 if ctx.layout == "shorts" else 110)
        total_chars = sum(len(c) for c in chunks)
        t = PAD_IN
        for j, c in enumerate(chunks):
            dt = voice_len * len(c) / total_chars
            t1 = t + dt if j < len(chunks) - 1 else min(D - 0.15, t + dt + PAD_OUT * 0.6)
            cues.append((t, t1, c))
            if sc.get("caption", True):
                p = caption_png(os.path.join(ctx.work, f"{tag}_cap{j}.png"), ctx.size, c, ctx.style, ctx.layout)
                pngs.append((p, f"between(t,{t:.3f},{t1:.3f})"))
            t = t1
    if sc.get("badge"):
        p = badge_png(os.path.join(ctx.work, f"{tag}_badge.png"), ctx.size, str(sc["badge"]), ctx.style, ctx.layout)
        pngs.append((p, f"gte(t,{0.3:.3f})"))
    if not pngs:
        return base, cues
    ins, parts, prev = ["-i", base], [], "[0:v]"
    for k, (p, enable) in enumerate(pngs, 1):
        ins += ["-loop", "1", "-framerate", ctx.fps, "-t", f"{D:.3f}", "-i", p]
        parts.append(f"{prev}[{k}:v]overlay=0:0:format=auto:enable='{enable}'[o{k}]")
        prev = f"[o{k}]"
    graph = ";".join(parts) + f";{prev}fps={ctx.fps},format=yuv420p,settb=AVTB[v]"
    out = os.path.join(ctx.work, f"{tag}_final.mp4")
    CH.ff(*ins, "-filter_complex", graph, "-map", "[v]", "-t", f"{D:.3f}", *CH.X264, out)
    return out, cues


def xfade_all(paths, D, out, transition="fade", T=XFADE):
    if len(paths) == 1:
        import shutil
        shutil.copy(paths[0], out)
        return out
    ins = []
    for p in paths:
        ins += ["-i", p]
    parts, prev, off = [], "[0:v]", D[0] - T
    for i in range(1, len(paths)):
        parts.append(f"{prev}[{i}:v]xfade=transition={transition}:duration={T:.3f}:offset={off:.3f}[x{i}]")
        prev = f"[x{i}]"
        off += D[i] - T
    CH.ff(*ins, "-filter_complex", ";".join(parts) + f";{prev}format=yuv420p[v]", "-map", "[v]",
          *CH.X264, out)
    return out


def build(plan, ep, style, opts, log=print, plan_dir="."):
    """Render the whole plan into episode folder `ep`. Returns the output mp4 path."""
    t0 = time.time()
    work, tts_dir = os.path.join(ep, "work"), os.path.join(ep, "tts")
    os.makedirs(work, exist_ok=True)
    cache = opts.get("cache") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
    size = LAYOUTS[plan["layout"]]
    scenes = plan["scenes"]

    # 1. narration
    backend = A.pick_backend(opts.get("tts", "auto"))
    log(f"[1/4] narration ({backend}) for {len(scenes)} scenes")
    voices = []
    for sc in scenes:
        if sc["say"]:
            wav, sec = A.speak(sc["say"], tts_dir, backend, opts.get("voice"), opts.get("rate", 0), log)
            voices.append((wav, sec))
        else:
            voices.append((None, 0.0))
    D, starts, total = timings(plan, [v[1] for v in voices])
    log(f"      video length {total:.1f}s: " + ", ".join(f"{sc['id']}={d:.1f}s" for sc, d in zip(scenes, D)))

    # 2 + 3. pictures, then captions/badges
    log("[2/4] pictures")
    finals, cues = [], []
    for i, (sc, d) in enumerate(zip(scenes, D)):
        tag = f"{i:02d}_{sc['id']}"
        ctx = Ctx(D=d, size=size, layout=plan["layout"], style=style, work=work, cache=cache,
                  plan_dir=plan_dir, opts=opts, log=log)
        ts = time.time()
        base = render(sc["shot"], ctx)
        final, sc_cues = overlay_scene(base, sc, d, voices[i][1], ctx, tag)
        finals.append(final)
        cues += [(starts[i] + a, starts[i] + b, t) for a, b, t in sc_cues]
        log(f"      {tag}: {sc['shot']['type']} {d:.1f}s ({time.time() - ts:.0f}s)")

    # 4. stitch + audio
    log("[3/4] stitching")
    video = xfade_all(finals, D, os.path.join(work, "video_noaudio.mp4"), plan.get("transition", "fade"))
    log("[4/4] audio")
    narr = A.narration_track([(w, s + PAD_IN) for (w, _), s in zip(voices, starts) if w], total,
                             os.path.join(ep, "narration.wav"))
    music = None
    mcfg = plan.get("music", style.get("music"))
    if mcfg and not opts.get("no_music"):
        import ambient
        music = os.path.join(ep, "music.wav")
        keys = ("key", "scale", "tempo", "brightness", "purr")
        ambient.render_ambient(music, duration=total + 1.0, seed=opts.get("seed", 0),
                               **{k: v for k, v in dict(mcfg).items() if k in keys})
    A.srt(cues, os.path.join(ep, "captions.srt"))
    from plan import slugify
    out = os.path.join(ep, f"{slugify(plan['title'])}_{plan['layout']}.mp4")
    A.mux(video, narr, music, out, total, style.get("music_volume", 0.45),
          has_voice=any(w for w, _ in voices) and backend != "silent")
    log(f"done: {out} ({total:.1f}s video, built in {(time.time() - t0) / 60:.1f} min)")
    return out
