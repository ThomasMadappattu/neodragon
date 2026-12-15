"""
The plan: one JSON file describes a whole video. Planners (cooking.py, explainer.py, an LLM, or
you by hand) only have to produce this; make_video.py renders it.

{
  "title": "Hash tables in 90 seconds",
  "style": "explainer",               cooking | explainer | any key in styles.STYLES
  "layout": "landscape",              landscape (1280x720) | hd (1920x1080) | shorts (1080x1920)
  "music": {"key": "D", "scale": "dorian", "tempo": 60} | false     (default: the style's music)
  "transition": "fade",               any ffmpeg xfade transition: fade, smoothleft, wipeleft, ...
  "scenes": [
    {"say": "Narration for this scene.",          what the voice says (also the caption + SRT)
     "shot": {"type": "mermaid", "code": "..."},  picture: title | bullets | mermaid | image | broll
     "badge": "O(1)",                             optional chip, top right
     "caption": true,                             burn the narration in as captions (default true)
     "min_seconds": 3,                            scene is never shorter than this
     "hold": 0.5}                                 extra seconds after the voice ends
  ]
}
"""
import json
import os
import re

from renderers import REGISTRY, load_all

LAYOUTS = {"landscape": (1280, 720), "hd": (1920, 1080), "shorts": (1080, 1920)}
SHOT_MIN = {"broll": 2.5}


def slugify(s, n=40):
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")[:n] or "video"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(plan, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=1, ensure_ascii=False)
    return path


def normalise(plan):
    """Fill defaults; raise ValueError listing every problem at once."""
    load_all()
    errs = []
    plan = dict(plan)
    plan.setdefault("title", "Untitled")
    plan.setdefault("style", "explainer")
    plan.setdefault("layout", "landscape")
    plan.setdefault("transition", "fade")
    if plan["layout"] not in LAYOUTS:
        errs.append(f"layout must be one of {list(LAYOUTS)}")
    scenes = plan.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        errs.append("plan needs a non-empty 'scenes' list")
        scenes = []
    out = []
    for i, sc in enumerate(scenes):
        if not isinstance(sc, dict):
            errs.append(f"scene {i}: must be an object")
            continue
        sc = dict(sc)
        sc.setdefault("id", f"s{i:02d}")
        sc["say"] = str(sc.get("say") or "").strip()
        sc.setdefault("caption", True)
        sc.setdefault("hold", 0.0)
        shot = sc.get("shot")
        if not isinstance(shot, dict) or "type" not in shot:
            errs.append(f"scene {i} ({sc['id']}): needs shot.type")
        elif shot["type"] not in REGISTRY:
            errs.append(f"scene {i} ({sc['id']}): unknown shot type {shot['type']!r} (known: {sorted(REGISTRY)})")
        else:
            missing = [k for k in REGISTRY[shot["type"]]["required"] if not shot.get(k)]
            if missing:
                errs.append(f"scene {i} ({sc['id']}): {shot['type']} shot needs {missing}")
        sc.setdefault("min_seconds", SHOT_MIN.get((shot or {}).get("type"), 2.0) if not sc["say"] else 0)
        out.append(sc)
    if errs:
        raise ValueError("plan problems:\n  - " + "\n  - ".join(errs))
    plan["scenes"] = out
    return plan


def plan_dir_of(path):
    return os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
