"""
Mermaid diagrams via mermaid-cli (mmdc), themed by the style, placed on the style background.

    {"type": "mermaid",
     "code": "flowchart LR\\n  base([Rice]) --> bowl{{Bowl}}\\n  sauce([Soy-ginger]) --> bowl",
     "heading": "The system",                         (optional, drawn above the diagram)
     "focus": [["base"], ["sauce"], ["bowl"]],        (optional, flowcharts only: node ids per step)
     "focus_mode": "reveal",                          reveal = earlier steps stay lit (default)
                                                      spotlight = only the current step is lit
     "focus_at": [0, 0.35, 0.7]}                      (optional start fractions of the scene)

Nodes named in `focus` but not lit yet are dimmed (style["dim"]); the current step gets
style["hot"]. Layout never jumps, because every step renders the same graph.

Install once (Node.js ARM64 from nodejs.org):  npm install -g @mermaid-js/mermaid-cli
On Windows the renderer drives Microsoft Edge (already installed) instead of downloading Chrome;
override with SHOTKIT_BROWSER=<path to chrome/edge exe>, SHOTKIT_MMDC=<path to mmdc(.cmd)>.
"""
import json
import math
import os
import re
import shutil
import subprocess

from PIL import Image

from overlays import background, draw_centered, fit_into, font
from renderers import renderer
from renderers.common import step_times, stills_to_video
from styles import rgba

BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
MAX_MAG = 2.6   # never blow a diagram up more than this vs. its natural (scale 1) size


def find_mmdc():
    exe = os.environ.get("SHOTKIT_MMDC") or shutil.which("mmdc")
    if exe:
        return [exe]
    npx = shutil.which("npx")
    if npx:
        return [npx, "-y", "@mermaid-js/mermaid-cli"]
    return None


def puppeteer_config(path):
    cfg = {"args": ["--no-sandbox", "--disable-gpu"]}
    exe = os.environ.get("SHOTKIT_BROWSER")
    if not exe and os.name == "nt":
        exe = next((p for p in BROWSERS if os.path.exists(p)), None)
    if exe:
        cfg["executablePath"] = exe
    with open(path, "w") as f:
        json.dump(cfg, f)
    return path


def is_flowchart(code):
    return bool(re.match(r"\s*(flowchart|graph)\b", code))


def with_focus(code, lit, hot, all_focus, style):
    if not is_flowchart(code) or not all_focus:
        return code
    out = [code.rstrip(), f"classDef dim {style['dim']}", f"classDef hot {style['hot']}"]
    dim = sorted(all_focus - lit)
    if dim:
        out.append("class " + ",".join(dim) + " dim")
    if hot:
        out.append("class " + ",".join(sorted(hot)) + " hot")
    return "\n".join(out)


def mmdc_png(code, style, scale, cache_dir, log=print):
    """Render code -> transparent PNG (cached). Raises RuntimeError on failure."""
    os.makedirs(cache_dir, exist_ok=True)
    cfg = dict(style["mermaid"])
    cfg.setdefault("flowchart", {"htmlLabels": True, "curve": "basis", "padding": 12})
    import hashlib
    key = hashlib.sha1(json.dumps([code, cfg, scale]).encode()).hexdigest()[:14]
    png = os.path.join(cache_dir, f"{key}.png")
    if os.path.exists(png):
        return png
    mmdc = find_mmdc()
    if not mmdc:
        raise RuntimeError("mermaid-cli not found (npm install -g @mermaid-js/mermaid-cli)")
    src, cfgf, pupf = png[:-4] + ".mmd", png[:-4] + ".config.json", os.path.join(cache_dir, "puppeteer.json")
    with open(src, "w", encoding="utf-8") as f:
        f.write(code)
    with open(cfgf, "w") as f:
        json.dump(cfg, f)
    puppeteer_config(pupf)
    cmd = [*mmdc, "-i", src, "-o", png, "-c", cfgf, "-p", pupf, "-b", "transparent", "-s", str(scale), "-q"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not os.path.exists(png):
        msg = (r.stderr or r.stdout or "").strip().splitlines()
        raise RuntimeError("mmdc failed: " + " | ".join(msg[-4:])[:600])
    return png


def check_mermaid(code, style, cache_dir):
    """True if the code renders (used by planners to reject bad LLM diagrams)."""
    try:
        mmdc_png(code, style, 1, cache_dir)
        return True
    except Exception:  # noqa: BLE001
        return False


def _box(ctx, has_heading):
    W, H = ctx.size
    if ctx.layout == "shorts":
        return int(W * 0.92), int(H * (0.48 if has_heading else 0.55)), int(H * (0.43 if has_heading else 0.40))
    return int(W * 0.88), int(H * (0.58 if has_heading else 0.68)), int(H * (0.48 if has_heading else 0.43))


def _compose(diagram_png, ctx, shot, mag_scale_1):
    W, H = ctx.size
    img = background(ctx.size, ctx.style)
    bw, bh, cy = _box(ctx, bool(shot.get("heading")))
    if shot.get("heading"):
        hs = int(H * (0.032 if ctx.layout == "shorts" else 0.058))
        draw_centered(img, shot["heading"], cy - bh / 2 - hs * 1.1, hs, ctx.style,
                      kind=ctx.style.get("title_font"), bold=True)
    d = Image.open(diagram_png).convert("RGBA")
    natural_w, natural_h = d.width / mag_scale_1, d.height / mag_scale_1   # size at scale 1
    k = min(bw / natural_w, bh / natural_h, MAX_MAG)
    d = d.resize((max(1, int(natural_w * k)), max(1, int(natural_h * k))), Image.LANCZOS)
    img.alpha_composite(d, (int((W - d.width) / 2), int(cy - d.height / 2)))
    return img


def _fallback(shot, ctx, err):
    """No mmdc / bad code: show the source so the video still builds, and say why in the log."""
    ctx.log(f"  mermaid: {err} -> showing diagram source instead")
    img = background(ctx.size, ctx.style)
    W, H = ctx.size
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    fnt = font(int(H * 0.028), "mono")
    lines = shot["code"].splitlines()[:18]
    y = H * 0.12
    if shot.get("heading"):
        draw_centered(img, shot["heading"], H * 0.08, int(H * 0.05), ctx.style, bold=True)
        y = H * 0.18
    for ln in lines:
        d.text((W * 0.12, y), ln, font=fnt, fill=rgba(ctx.style["muted"]))
        y += H * 0.036
    png = os.path.join(ctx.work, f"mermaid_fallback_{ctx.key(shot)}.png")
    img.save(png)
    return png


@renderer("mermaid", required=("code",))
def render_mermaid(shot, ctx):
    code = shot["code"].strip()
    steps = [set(s) if isinstance(s, (list, tuple)) else {str(s)} for s in (shot.get("focus") or [])]
    all_focus = set().union(*steps) if steps else set()
    mode = shot.get("focus_mode", "reveal")
    variants = []
    if steps and is_flowchart(code):
        lit = set()
        for s in steps:
            lit = (lit | s) if mode == "reveal" else set(s)
            variants.append(with_focus(code, set(lit), s, all_focus, ctx.style))
    else:
        if steps:
            ctx.log("  mermaid: focus only works on flowchart/graph diagrams; ignoring it")
        variants = [code]

    cache = os.path.join(ctx.cache, "mermaid")
    bw, bh, _ = _box(ctx, bool(shot.get("heading")))
    pngs = []
    try:
        probe = Image.open(mmdc_png(variants[0], ctx.style, 1, cache))         # natural size
        mag = min(bw / probe.width, bh / probe.height, MAX_MAG)
        scale = max(1, min(6, math.ceil(mag)))                               # render crisp at this scale
        for i, v in enumerate(variants):
            dpng = mmdc_png(v, ctx.style, scale, cache)
            frame = _compose(dpng, ctx, shot, scale)
            p = os.path.join(ctx.work, f"mermaid_{ctx.key(shot, ctx.size)}_{i}.png")
            frame.save(p)
            pngs.append(p)
    except Exception as e:  # noqa: BLE001
        pngs = [_fallback(shot, ctx, e)]
    durs = step_times(len(pngs), ctx.D, shot.get("focus_at"))
    return stills_to_video(list(zip(pngs, durs)), ctx, f"mermaid_{ctx.key(shot, ctx.size, ctx.D)}",
                           zoom=shot.get("zoom", "in"), zoom_amount=0.025)
