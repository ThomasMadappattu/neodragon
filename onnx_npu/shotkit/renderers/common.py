"""Shared video helpers for renderers: PNG sequences -> video with a gentle zoom."""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # shotkit/
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "cat_haiku"))        # reuse Cat Haiku's ffmpeg helpers
import compose as CH  # noqa: E402,F401  (ff, X264, boomerang, fit_duration, placeholder_clip)


def _concat_line(p):
    p = os.path.abspath(p).replace("\\", "/").replace("'", "'\\''")
    return f"file '{p}'"


def step_times(n, D, at=None):
    """Durations for n steps filling D seconds. `at` = optional start fractions, e.g. [0, .3, .7]."""
    if n <= 0:
        return []
    if at and len(at) == n:
        starts = [max(0.0, min(1.0, float(a))) * D for a in at]
    else:
        starts = [i * D / n for i in range(n)]
    starts[0] = 0.0
    ends = starts[1:] + [D]
    return [max(1.0 / 24, e - s) for s, e in zip(starts, ends)]


def stills_to_video(frames, ctx, tag, zoom="in", zoom_amount=0.06):
    """frames = [(png, seconds), ...] (sizes = ctx.size). Returns an mp4 of exactly ctx.D seconds.
    zoom: in | out | none - one continuous slow zoom across all frames (2x supersampled, no jitter)."""
    W, H = ctx.size
    D, fps = ctx.D, ctx.fps
    out = os.path.join(ctx.work, f"{tag}.mp4")
    lst = os.path.join(ctx.work, f"{tag}.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for png, sec in frames:
            f.write(f"{_concat_line(png)}\nduration {sec:.4f}\n")
        f.write(_concat_line(frames[-1][0]) + "\n")  # concat demuxer: repeat last so its duration counts
    n = max(1, int(round(D * fps)))
    rate = zoom_amount / n
    z = {"in": f"1+{rate:.8f}*on", "out": f"{1 + zoom_amount:.5f}-{rate:.8f}*on"}.get(zoom, "1")
    vf = (f"fps={fps},scale={W * 2}:{H * 2}:flags=lanczos,"
          f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={fps},"
          f"format=yuv420p")
    CH.ff("-f", "concat", "-safe", "0", "-i", lst, "-vf", vf, "-frames:v", n, "-r", fps,
          *CH.X264, out, log=ctx.opts.get("ffmpeg_log"))
    return out
