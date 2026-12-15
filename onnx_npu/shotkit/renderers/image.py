"""Your own photo / drawing with a slow zoom: {"type": "image", "path": "photos/bowl.jpg",
"fit": "cover" | "contain", "zoom": "in" | "out" | "none"}. Paths are relative to the plan file."""
import os

from PIL import Image, ImageFilter

from overlays import background, fit_into
from renderers import renderer
from renderers.common import stills_to_video


@renderer("image", required=("path",))
def render_image(shot, ctx):
    W, H = ctx.size
    src = Image.open(ctx.path(shot["path"])).convert("RGBA")
    if shot.get("fit", "cover") == "cover":
        k = max(W / src.width, H / src.height)
        im = src.resize((int(src.width * k + 0.5), int(src.height * k + 0.5)), Image.LANCZOS)
        x, y = (im.width - W) // 2, (im.height - H) // 2
        img = im.crop((x, y, x + W, y + H))
    else:  # contain on a blurred copy (good for portrait photos in landscape and vice versa)
        k = max(W / src.width, H / src.height)
        bg = src.resize((int(src.width * k + 0.5), int(src.height * k + 0.5))).filter(ImageFilter.GaussianBlur(30))
        x, y = (bg.width - W) // 2, (bg.height - H) // 2
        img = background(ctx.size, ctx.style)
        img.alpha_composite(bg.crop((x, y, x + W, y + H)))
        fg = fit_into(src, int(W * 0.94), int(H * 0.94))
        img.alpha_composite(fg, ((W - fg.width) // 2, (H - fg.height) // 2))
    png = os.path.join(ctx.work, f"image_{ctx.key(shot, ctx.size)}.png")
    img.convert("RGB").save(png)
    return stills_to_video([(png, ctx.D)], ctx, f"image_{ctx.key(shot, ctx.size, ctx.D)}",
                           zoom=shot.get("zoom", "in"))
