"""
shotkit: narrated cooking / explainer videos from a JSON plan, on the Snapdragon laptop.

  # explainer from your markdown outline (each ## section = one scene, ```mermaid blocks = diagrams)
  python make_video.py explainer --outline examples/hash_tables.md
  python make_video.py explainer --outline notes.md --llm_diagrams       # LLM sketches missing diagrams

  # cooking from a recipe JSON, or let the LLM draft the recipe for a dish + system
  python make_video.py cooking --recipe examples/recipe_tofu_bowl.json
  python make_video.py cooking --dish "chana masala" --system tadka
  python make_video.py systems                                           # list cooking systems

  # any plan JSON (hand-written, or edited plan.json from an earlier episode)
  python make_video.py render examples/plan_minimal.json

Common options: --layout landscape|hd|shorts  --tts auto|sapi|piper|silent  --voice "Microsoft Zira Desktop"
  --rate -2..2  --no_music  --placeholder (fast fake b-roll)  --plan_only  --episode <dir> (re-use cache)
Output: onnx_npu/shotkit/episodes/<date>_<title>/  video, plan.json, captions.srt, narration.wav, log.txt
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import plan as P  # noqa: E402
from styles import get_style  # noqa: E402


def make_logger(path):
    f = open(path, "a", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")
        f.flush()
    return log


def episode_dir(args, title):
    if args.episode:
        os.makedirs(args.episode, exist_ok=True)
        return args.episode
    ep = os.path.join(args.out or os.path.join(HERE, "episodes"),
                      time.strftime("%Y%m%d-%H%M") + "_" + P.slugify(title, 30))
    os.makedirs(ep, exist_ok=True)
    return ep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render a plan JSON")
    r.add_argument("plan")
    c = sub.add_parser("cooking", help="Cooking in Systems video")
    c.add_argument("--recipe", help="recipe JSON (see planners/cooking.py)")
    c.add_argument("--dish", help="let the LLM draft the recipe for this dish")
    c.add_argument("--system", default="base_sauce_protein")
    e = sub.add_parser("explainer", help="explainer video from a markdown outline")
    e.add_argument("--outline", required=True)
    e.add_argument("--llm_diagrams", action="store_true", help="LLM draws diagrams for bare sections")
    sub.add_parser("systems", help="list the cooking systems")
    for p in (r, c, e):
        p.add_argument("--layout", choices=list(P.LAYOUTS), default=None)
        p.add_argument("--style", default=None, help="style name (default from plan / planner)")
        p.add_argument("--style_file", default=None, help="JSON with style overrides")
        p.add_argument("--title", default=None)
        p.add_argument("--tts", default="auto", choices=["auto", "sapi", "piper", "silent"])
        p.add_argument("--voice", default=None, help="SAPI voice name, or Piper voice .onnx")
        p.add_argument("--rate", type=int, default=0, help="speech rate -10..10 (SAPI), ~-3..3 sensible")
        p.add_argument("--no_music", action="store_true")
        p.add_argument("--placeholder", action="store_true", help="fake b-roll clips (test the pipeline fast)")
        p.add_argument("--no_safety", action="store_true", help="pass --no_safety to Neodragon")
        p.add_argument("--plan_only", action="store_true", help="write plan.json and stop")
        p.add_argument("--episode", default=None, help="existing episode folder (re-uses its cache)")
        p.add_argument("--out", default=None, help="parent folder for episodes")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--llm_url", default=os.environ.get("SHOTKIT_LLM_URL", os.environ.get("CAT_HAIKU_LLM_URL", "npu")))
        p.add_argument("--llm_model", default=os.environ.get("SHOTKIT_LLM_MODEL"))
        p.add_argument("--llm_key", default=os.environ.get("SHOTKIT_LLM_KEY"))
    args = ap.parse_args()

    if args.cmd == "systems":
        from planners.cooking import SYSTEMS
        for k, s in SYSTEMS.items():
            print(f"{k:20s} {s['name']:28s} slots: {', '.join(s['slots'])}")
        return

    try:  # keep Windows awake during long renders
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:  # noqa: BLE001
        pass

    plan_dir = os.getcwd()
    boot_log = print
    # ---------------------------------------------------------------- plan
    if args.cmd == "render":
        plan = P.load(args.plan)
        plan_dir = P.plan_dir_of(args.plan)
    elif args.cmd == "cooking":
        from planners import cooking
        if args.recipe:
            with open(args.recipe, encoding="utf-8") as f:
                recipe = json.load(f)
            plan_dir = P.plan_dir_of(args.recipe)
        elif args.dish:
            if args.system not in cooking.SYSTEMS:
                raise SystemExit(f"--system must be one of {list(cooking.SYSTEMS)}")
            from planners.llm import LLM
            with LLM(args.llm_url, args.llm_model, args.llm_key, log=boot_log) as llm:  # worker exits here
                recipe = cooking.draft_recipe(args.dish, args.system, llm, boot_log)
        else:
            raise SystemExit("cooking needs --recipe file.json or --dish \"...\"")
        plan = cooking.build_plan(recipe, args.layout or "landscape")
    else:  # explainer
        from planners import explainer
        with open(args.outline, encoding="utf-8") as f:
            md = f.read()
        plan_dir = P.plan_dir_of(args.outline)
        llm = check = None
        if args.llm_diagrams:
            from planners.llm import LLM
            from renderers.mermaid import check_mermaid
            st = get_style(args.style or "explainer", args.style_file)
            cache = os.path.join(HERE, "cache", "mermaid_check")
            check = lambda code: check_mermaid(code, st, cache)  # noqa: E731
            llm = LLM(args.llm_url, args.llm_model, args.llm_key, log=boot_log)
        try:
            plan = explainer.build_plan(md, args.layout or "landscape", args.style or "explainer", llm, check,
                                        boot_log)
        finally:
            if llm:
                llm.close()

    if args.layout:
        plan["layout"] = args.layout
    if args.style:
        plan["style"] = args.style
    if args.title:
        plan["title"] = args.title
    plan = P.normalise(plan)

    ep = episode_dir(args, plan["title"])
    log = make_logger(os.path.join(ep, "log.txt"))
    P.save(plan, os.path.join(ep, "plan.json"))
    log(f"plan: {len(plan['scenes'])} scenes -> {os.path.join(ep, 'plan.json')}")
    if args.plan_only:
        log("--plan_only: edit plan.json, then:  make_video.py render \"" + os.path.join(ep, "plan.json")
            + f"\" --episode \"{ep}\"")
        return

    import assemble
    style = get_style(plan["style"], args.style_file)
    opts = {"tts": args.tts, "voice": args.voice, "rate": args.rate, "no_music": args.no_music,
            "placeholder": args.placeholder, "no_safety": args.no_safety, "seed": args.seed}
    assemble.build(plan, ep, style, opts, log=log, plan_dir=plan_dir)


if __name__ == "__main__":
    main()
