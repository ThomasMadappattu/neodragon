"""
PIL drawing helpers: fonts, wrapped text, backgrounds, caption boxes, badges.
Everything returns / writes RGBA images of the full frame size, so ffmpeg only ever overlays at 0,0.
"""
import os
import re

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from styles import rgba

FONTS = {
    "sans": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc"],
    "sans_bold": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "serif": ["C:/Windows/Fonts/georgia.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"],
    "serif_bold": ["C:/Windows/Fonts/georgiab.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"],
    "mono": ["C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
}


def font(size, kind="sans", bold=False):
    for p in FONTS.get(kind + ("_bold" if bold else ""), []) + FONTS.get(kind, []):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def wrap(draw, text, fnt, max_w):
    lines = []
    for para in str(text).split("\n"):
        cur = ""
        for w in para.split():
            trial = (cur + " " + w).strip()
            if draw.textlength(trial, font=fnt) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def background(size, style):
    """Vertical gradient bg -> bg2."""
    W, H = size
    a, b = rgba(style["bg"]), rgba(style["bg2"])
    img = Image.new("RGBA", (W, H))
    d = ImageDraw.Draw(img)
    for y in range(H):
        k = y / max(1, H - 1)
        d.line([(0, y), (W, y)], fill=tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3)) + (255,))
    return img


def draw_centered(img, text, y_center, size_px, style, kind=None, bold=False, color=None, max_w_frac=0.86,
                  shadow=False):
    d = ImageDraw.Draw(img)
    fnt = font(size_px, kind or style["font"], bold)
    lines = wrap(d, text, fnt, int(img.width * max_w_frac))
    lh = int(size_px * 1.28)
    y0 = int(y_center - lh * len(lines) / 2)
    fill = rgba(color or style["fg"])
    if shadow:
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        for i, ln in enumerate(lines):
            x = (img.width - d.textlength(ln, font=fnt)) / 2
            sd.text((x + 2, y0 + i * lh + 3), ln, font=fnt, fill=(0, 0, 0, 170))
        img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(max(2, size_px // 12))))
        d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        x = (img.width - d.textlength(ln, font=fnt)) / 2
        d.text((x, y0 + i * lh), ln, font=fnt, fill=fill)
    return y0 + lh * len(lines)


def caption_chunks(text, max_chars=110):
    """Split narration into caption-sized pieces (sentence aware)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(text).strip()) if s.strip()]
    chunks, cur = [], ""
    for s in sents:
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        chunks.append(cur)
    out = []
    for c in chunks:  # a single very long sentence: split on words
        while len(c) > max_chars * 1.5:
            cut = c.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            out.append(c[:cut])
            c = c[cut:].strip()
        out.append(c)
    return out


def caption_png(path, size, text, style, layout):
    """Rounded translucent box with the caption text, near the bottom (above Shorts UI)."""
    W, H = size
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    fs = 44 if layout == "shorts" else 32
    fnt = font(fs, style["font"])
    max_w = int(W * (0.84 if layout == "shorts" else 0.78))
    lines = wrap(d, text, fnt, max_w)
    lh = int(fs * 1.3)
    box_w = max(d.textlength(l, font=fnt) for l in lines) + 2 * int(fs * 0.8)
    box_h = lh * len(lines) + int(fs * 0.9)
    cy = int(H * 0.80) if layout == "shorts" else H - 40 - box_h // 2
    x0, y0 = (W - box_w) / 2, cy - box_h / 2
    d.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=int(fs * 0.6), fill=rgba(style["caption_bg"]))
    for i, ln in enumerate(lines):
        x = (W - d.textlength(ln, font=fnt)) / 2
        d.text((x, y0 + int(fs * 0.45) + i * lh), ln, font=fnt, fill=rgba(style["caption_fg"]))
    img.save(path)
    return path


def badge_png(path, size, text, style, layout, corner="right"):
    """Small accent chip in a top corner: '12 min', 'Step 2', 'O(1)' ..."""
    W, H = size
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    fs = 40 if layout == "shorts" else 28
    fnt = font(fs, style["font"], bold=True)
    tw = d.textlength(text, font=fnt)
    pad = int(fs * 0.55)
    bw, bh = tw + 2 * pad, fs + 2 * pad
    top = int(H * 0.06) if layout == "shorts" else 28
    x0 = W - bw - 32 if corner == "right" else 32
    d.rounded_rectangle([x0, top, x0 + bw, top + bh], radius=bh // 2, fill=rgba(style["accent"]))
    d.text((x0 + pad, top + pad - fs * 0.12), text, font=fnt, fill=(255, 255, 255, 255))
    img.save(path)
    return path


def merge_pngs(paths, out):
    base = None
    for p in paths:
        im = Image.open(p).convert("RGBA")
        base = im if base is None else Image.alpha_composite(base, im)
    base.save(out)
    return out


def fit_into(img, box_w, box_h, upscale=True):
    """Resize keeping aspect so img fits in box (optionally allow growing)."""
    k = min(box_w / img.width, box_h / img.height)
    if not upscale:
        k = min(k, 1.0)
    return img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.LANCZOS)
