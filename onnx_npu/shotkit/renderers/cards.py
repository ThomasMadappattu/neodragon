"""Text shots: title cards and bullet lists (optionally revealed one item at a time)."""
import os

from PIL import ImageDraw

from overlays import background, draw_centered, font, wrap
from renderers import renderer
from renderers.common import step_times, stills_to_video
from styles import rgba


@renderer("title", required=("title",))
def render_title(shot, ctx):
    """{"type": "title", "title": "...", "subtitle": "...", "kicker": "small label above"}"""
    W, H = ctx.size
    img = background(ctx.size, ctx.style)
    big = int(H * (0.045 if ctx.layout == "shorts" else 0.085))
    cy = H * (0.40 if ctx.layout == "shorts" else 0.42)
    if shot.get("kicker"):
        draw_centered(img, shot["kicker"].upper(), cy - big * 1.35, int(big * 0.36), ctx.style,
                      bold=True, color=ctx.style["accent"])
    y = draw_centered(img, shot["title"], cy, big, ctx.style, kind=ctx.style.get("title_font"), bold=True)
    if shot.get("subtitle"):
        draw_centered(img, shot["subtitle"], y + big * 0.55, int(big * 0.42), ctx.style,
                      color=ctx.style["muted"])
    png = os.path.join(ctx.work, f"title_{ctx.key(shot, ctx.size)}.png")
    img.save(png)
    return stills_to_video([(png, ctx.D)], ctx, os.path.basename(png)[:-4], zoom=shot.get("zoom", "in"))


@renderer("bullets", required=("items",))
def render_bullets(shot, ctx):
    """{"type": "bullets", "heading": "You'll need", "items": ["rice", "tofu"], "reveal": true,
        "reveal_at": [0, 0.2, 0.5]}   - reveal: items appear one by one over the scene"""
    W, H = ctx.size
    items = [str(x) for x in shot["items"]]
    reveal = shot.get("reveal", True) and len(items) > 1
    fs = int(H * (0.026 if ctx.layout == "shorts" else 0.05))
    hs = int(fs * 1.35)
    probe = background(ctx.size, ctx.style)
    d = ImageDraw.Draw(probe)
    fnt = font(fs, ctx.style["font"])
    max_w = int(W * 0.70)
    wrapped = [wrap(d, it, fnt, max_w) for it in items]
    lh = int(fs * 1.3)
    gap = int(fs * 0.55)
    block_h = sum(len(w) * lh for w in wrapped) + gap * (len(items) - 1)
    head_h = int(hs * 1.9) if shot.get("heading") else 0
    top = (H * (0.42 if ctx.layout == "shorts" else 0.44)) - (block_h + head_h) / 2
    widest = max(d.textlength(l, font=fnt) for w in wrapped for l in w)
    x0 = int((W - widest) / 2 + fs * 0.4)

    def frame(k):
        img = background(ctx.size, ctx.style)
        dr = ImageDraw.Draw(img)
        if shot.get("heading"):
            draw_centered(img, shot["heading"], top + hs * 0.6, hs, ctx.style,
                          kind=ctx.style.get("title_font"), bold=True)
            dr = ImageDraw.Draw(img)
        y = top + head_h
        for i, lines in enumerate(wrapped):
            if i <= k:
                r = fs * 0.18
                cy = y + lh * 0.55
                dr.ellipse([x0 - fs * 0.85 - r, cy - r, x0 - fs * 0.85 + r, cy + r], fill=rgba(ctx.style["accent"]))
                for j, ln in enumerate(lines):
                    dr.text((x0, y + j * lh), ln, font=fnt, fill=rgba(ctx.style["fg"]))
            y += len(lines) * lh + gap
        png = os.path.join(ctx.work, f"bullets_{ctx.key(shot, ctx.size)}_{k}.png")
        img.save(png)
        return png

    if reveal:
        at = shot.get("reveal_at") or [0.7 * i / len(items) for i in range(len(items))]  # all visible by 70%
        durs = step_times(len(items), ctx.D, at)
        frames = [(frame(k), durs[k]) for k in range(len(items))]
    else:
        frames = [(frame(len(items) - 1), ctx.D)]
    return stills_to_video(frames, ctx, f"bullets_{ctx.key(shot, ctx.size, ctx.D)}", zoom=shot.get("zoom", "in"),
                           zoom_amount=0.03)
