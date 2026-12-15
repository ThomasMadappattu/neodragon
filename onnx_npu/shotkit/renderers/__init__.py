"""
Shot renderer registry.

A renderer turns one `shot` dict into a silent video of EXACTLY ctx.D seconds at ctx.size,
ctx.fps. Captions, badges, narration and music are added later by assemble.py, so a renderer
only draws the picture.

Add a new shot type:

    # renderers/my_shot.py
    from renderers import renderer

    @renderer("my_shot", required=("text",))
    def render_my_shot(shot, ctx):
        png = ...                                   # draw something with PIL
        return stills_to_video([(png, ctx.D)], ctx, "my_shot")

then import it in load_all() below. Plans can now use {"type": "my_shot", "text": "..."}.
"""
import hashlib
import importlib
import json
import os
from dataclasses import dataclass, field

REGISTRY = {}


def renderer(name, required=()):
    def deco(fn):
        REGISTRY[name] = {"fn": fn, "required": tuple(required)}
        return fn
    return deco


@dataclass
class Ctx:
    D: float                 # scene length (s)
    size: tuple              # (W, H)
    layout: str              # landscape | hd | shorts
    style: dict
    work: str                # per-episode work dir
    cache: str               # cross-episode cache dir (mermaid PNGs, Neodragon clips)
    fps: int = 24
    plan_dir: str = "."      # relative paths in the plan are resolved against this
    opts: dict = field(default_factory=dict)   # placeholder, no_safety, seed, ...
    log: object = print

    def key(self, *parts):
        """Stable short hash for cache file names."""
        h = hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()
        return h[:12]

    def path(self, rel):
        return rel if os.path.isabs(rel) else os.path.normpath(os.path.join(self.plan_dir, rel))


def load_all():
    for mod in ("cards", "mermaid", "image", "broll"):
        importlib.import_module(f"renderers.{mod}")
    return REGISTRY


def render(shot, ctx):
    t = shot.get("type")
    if t not in REGISTRY:
        raise ValueError(f"unknown shot type {t!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[t]["fn"](shot, ctx)
