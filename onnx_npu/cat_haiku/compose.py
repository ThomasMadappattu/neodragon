"""
ffmpeg composition for Cat Haiku: shot extension (boomerang / slow-motion / chained clips),
layout (landscape 1280x800 or YouTube Shorts 1080x1920), haiku text overlays, cross-fades,
title card and music mux. Uses the ffmpeg bundled with imageio-ffmpeg, else ffmpeg on PATH.
"""
import os
import re
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS = 24
LAYOUTS = {"landscape": (1280, 800), "shorts": (1080, 1920)}
X264 = ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p"]


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("ffmpeg not found: pip install imageio-ffmpeg, or put ffmpeg on PATH")
        return exe


def ff(*args, log=None):
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", *map(str, args)]
    if log:
        log("ffmpeg " + " ".join(f'"{a}"' if " " in str(a) else str(a) for a in cmd[1:]))
    subprocess.run(cmd, check=True)


def count_frames(path):
    p = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.findall(r"frame=\s*(\d+)", p.stderr)
    if not m:
        raise RuntimeError(f"could not count frames of {path}:\n{p.stderr[-500:]}")
    return int(m[-1])


# ------------------------------------------------------------------ fonts & text cards
FONT_CANDIDATES = {
    "italic": ["C:/Windows/Fonts/georgiai.ttf", "C:/Windows/Fonts/segoeuii.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"],
    "regular": ["C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/segoeui.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/System/Library/Fonts/Supplemental/Georgia.ttf"],
}


def font(size, style="italic"):
    for p in FONT_CANDIDATES[style]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def _text_block(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=fnt) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def text_card(path, size, text, y_center, font_size, style="italic", opacity=255, shadow=True):
    """Transparent PNG with centred, wrapped text and a soft shadow."""
    W, H = size
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    fnt = font(font_size, style)
    lines = _text_block(d, text, fnt, int(W * 0.86))
    lh = int(font_size * 1.3)
    y0 = int(y_center - lh * len(lines) / 2)
    if shadow:
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        for i, ln in enumerate(lines):
            x = (W - d.textlength(ln, font=fnt)) / 2
            sd.text((x + 2, y0 + i * lh + 3), ln, font=fnt, fill=(0, 0, 0, 200))
        img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(max(2, font_size // 10))))
        d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        x = (W - d.textlength(ln, font=fnt)) / 2
        d.text((x, y0 + i * lh), ln, font=fnt, fill=(255, 250, 240, opacity))
    img.save(path)
    return path


def line_card(path, layout, text):
    W, H = LAYOUTS[layout]
    if layout == "shorts":
        return text_card(path, (W, H), text, y_center=int(H * 0.76), font_size=56)
    return text_card(path, (W, H), text, y_center=H - 95, font_size=46)


def title_card(path, layout, title, channel="Cat Haiku"):
    W, H = LAYOUTS[layout]
    if title.strip().lower() == channel.lower():
        title = ""
    if layout == "shorts":
        a = text_card(path + ".a.png", (W, H), channel, y_center=210, font_size=78, style="regular")
        b = text_card(path + ".b.png", (W, H), title, y_center=310, font_size=50)
    else:
        a = text_card(path + ".a.png", (W, H), channel, y_center=48, font_size=34, style="regular", opacity=230)
        b = text_card(path + ".b.png", (W, H), title, y_center=92, font_size=26, opacity=210)
    img = Image.alpha_composite(Image.open(a), Image.open(b)) if title else Image.open(a)
    img.save(path)
    os.remove(a)
    os.remove(b)
    return path


# ------------------------------------------------------------------ shot extension
def boomerang(src, dst, log=None):
    """forward + reversed (endpoints dropped) = seamless loop."""
    n = count_frames(src)
    ff("-i", src, "-filter_complex",
       f"[0:v]fps={FPS},split[a][b];[b]reverse,trim=start_frame=1:end_frame={n - 1},setpts=PTS-STARTPTS[r];"
       f"[a][r]concat=n=2:v=1:a=0,setpts=PTS-STARTPTS[v]",
       "-map", "[v]", *X264, dst, log=log)
    return dst


def chain(clips, dst, log=None):
    """Concatenate clips that continue each other (each next clip starts from the previous last frame,
    so its first frame is dropped)."""
    ins, parts = [], []
    for i, c in enumerate(clips):
        ins += ["-i", c]
        trim = ",trim=start_frame=1" if i else ""
        parts.append(f"[{i}:v]fps={FPS}{trim},setpts=PTS-STARTPTS[v{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(clips))) + \
        f"concat=n={len(clips)}:v=1:a=0[v]"
    ff(*ins, "-filter_complex", graph, "-map", "[v]", *X264, dst, log=log)
    return dst


def fit_duration(src, dst, D, mode, max_slow=2.0, log=None):
    """Make `src` exactly D seconds: loop (seamless sources), or slow down with motion
    interpolation (up to max_slow) and hold the last frame for the rest."""
    L = count_frames(src) / FPS
    if mode == "loop":
        ff("-stream_loop", "-1", "-i", src, "-t", f"{D:.3f}", "-vf", f"fps={FPS},setpts=PTS-STARTPTS",
           *X264, dst, log=log)
        return dst
    f = min(max_slow, D / L) if D > L else 1.0
    vf = f"fps={FPS},setpts={f:.4f}*PTS"
    if f > 1.01:
        vf += f",minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
    vf += f",tpad=stop_mode=clone:stop_duration={D:.3f},trim=duration={D:.3f},setpts=PTS-STARTPTS"
    ff("-i", src, "-vf", vf, *X264, dst, log=log)
    return dst


def build_shot_base(loop, clips, D, workdir, tag, max_slow=2.0, log=None):
    os.makedirs(workdir, exist_ok=True)
    out = os.path.join(workdir, f"{tag}_base.mp4")
    if loop == "boomerang":
        b = boomerang(clips[0], os.path.join(workdir, f"{tag}_boom.mp4"), log)
        return fit_duration(b, out, D, "loop", log=log)
    if loop == "chain" and len(clips) > 1:
        c = chain(clips, os.path.join(workdir, f"{tag}_chain.mp4"), log)
        return fit_duration(c, out, D, "slow", max_slow, log)
    return fit_duration(clips[0], out, D, "slow", max_slow, log)  # slowmo (or chain with 1 clip)


# ------------------------------------------------------------------ layout + text, cross-fades, mux
def render_shot(base, line_png, dst, D, layout, log=None):
    W, H = LAYOUTS[layout]
    if layout == "shorts":
        vid = (f"[0:v]split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
               f"boxblur=30:3,eq=brightness=-0.12:saturation=0.8[bg];"
               f"[b]scale={W}:-2:flags=lanczos,setsar=1[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2-140[v]")
    else:
        vid = f"[0:v]scale={W}:{H}:flags=lanczos,setsar=1[v]"
    txt = (f"[1:v]format=rgba,fade=t=in:st=0.35:d=0.8:alpha=1,"
           f"fade=t=out:st={max(0.5, D - 1.05):.3f}:d=0.7:alpha=1[t]")
    graph = f"{vid};{txt};[v][t]overlay=0:0:format=auto,fps={FPS},format=yuv420p,settb=AVTB[o]"
    ff("-i", base, "-loop", "1", "-framerate", FPS, "-t", f"{D:.3f}", "-i", line_png,
       "-filter_complex", graph, "-map", "[o]", "-t", f"{D:.3f}", *X264, dst, log=log)
    return dst


def crossfade(shots, dst, D, T, log=None):
    ins = []
    for s in shots:
        ins += ["-i", s]
    if len(shots) == 1:
        shutil.copy(shots[0], dst)
        return dst
    parts, prev = [], "[0:v]"
    for i in range(1, len(shots)):
        out = f"[x{i}]"
        parts.append(f"{prev}[{i}:v]xfade=transition=fade:duration={T:.3f}:offset={i * (D - T):.3f}{out}")
        prev = out
    graph = ";".join(parts) + f";{prev}format=yuv420p[v]"
    ff(*ins, "-filter_complex", graph, "-map", "[v]", *X264, dst, log=log)
    return dst


def finalize(video, title_png, music, dst, total, log=None):
    graph = ("[1:v]format=rgba,fade=t=in:st=0.2:d=1.0:alpha=1[tt];"
             "[0:v][tt]overlay=0:0:format=auto,format=yuv420p[v]")
    ff("-i", video, "-loop", "1", "-framerate", FPS, "-t", f"{total:.3f}", "-i", title_png, "-i", music,
       "-filter_complex", graph, "-map", "[v]", "-map", "2:a", *X264, "-c:a", "aac", "-b:a", "192k",
       "-t", f"{total:.3f}", "-movflags", "+faststart", dst, log=log)
    return dst


# ------------------------------------------------------------------ placeholder clips (pipeline tests)
def placeholder_clip(dst, label, seed=0, size=(512, 320), frames=49, first_frame=None, log=None):
    """A 2-second stand-in for a Neodragon clip: slow zoom on a test card (or on first_frame)."""
    W, H = size
    png = dst + ".png"
    if first_frame:
        Image.open(first_frame).convert("RGB").resize((W, H)).save(png)
    else:
        import random
        r = random.Random(seed)
        c1 = (r.randint(40, 200), r.randint(40, 200), r.randint(40, 200))
        img = Image.new("RGB", (W, H), c1)
        d = ImageDraw.Draw(img)
        for y in range(H):
            k = y / H
            d.line([(0, y), (W, y)], fill=tuple(int(v * (0.6 + 0.4 * k)) for v in c1))
        d.ellipse([W // 2 - 60, H // 2 - 50, W // 2 + 60, H // 2 + 60], fill=(250, 170, 60))  # "cat"
        d.polygon([(W // 2 - 55, H // 2 - 30), (W // 2 - 35, H // 2 - 85), (W // 2 - 15, H // 2 - 45)], fill=(250, 170, 60))
        d.polygon([(W // 2 + 55, H // 2 - 30), (W // 2 + 35, H // 2 - 85), (W // 2 + 15, H // 2 - 45)], fill=(250, 170, 60))
        d.text((10, 10), label, font=font(22, "regular"), fill=(255, 255, 255))
        img.save(png)
    ff("-loop", "1", "-i", png, "-vf",
       f"scale={W * 2}:{H * 2},zoompan=z='1+0.0025*on':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS}",
       "-frames:v", frames, *X264, dst, log=log)
    last = dst.replace(".mp4", "_last_frame.png")
    ff("-sseof", "-0.2", "-i", dst, "-update", "1", "-frames:v", "1", last)
    os.remove(png)
    return dst
