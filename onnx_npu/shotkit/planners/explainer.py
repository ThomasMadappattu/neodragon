"""
Markdown outline -> explainer video plan. You write the script; each `##` section is one scene.

    # Hash tables in 90 seconds
    A hash table finds things without searching.          <- intro narration (title scene)

    ## The idea
    A hash function turns a key into a bucket number.     <- narration
    ```mermaid                                            <- picture (optional)
    flowchart LR
      key(["'cat'"]) --> h[["hash()"]] --> b["bucket 3"]
    ```
    <!-- focus: key | h | b -->                           <- reveal steps (node ids, `,` within a step)
    <!-- badge: O(1) -->

    ## Collisions
    Two keys can land in the same bucket ...
    - chaining: keep a small list per bucket              <- bullets become the picture
    - open addressing: probe the next bucket              <- if there is no diagram

    ## Outro
    <!-- broll: a cute toon cat reading a big book under a lamp -->   <- Neodragon clip
    <!-- image: pics/diagram.png -->                                 <- or your own picture

Picture priority per section: mermaid > broll > image > bullets > title card (the heading).
With --llm_diagrams, sections without a picture ask the LLM for a small flowchart (checked with mmdc).
"""
import re

COMMENT = re.compile(r"<!--\s*(\w+)\s*:\s*(.*?)\s*-->", re.S)
FENCE = re.compile(r"```mermaid\s*\n(.*?)```", re.S)


def parse(md):
    title, intro, sections, cur = "Untitled", [], [], None
    md = md.replace("\r\n", "\n")
    blocks = re.split(r"^(#{1,2})\s+(.+)$", md, flags=re.M)
    # blocks = [pre, hashes, heading, body, hashes, heading, body, ...]
    pre = blocks[0]
    for i in range(1, len(blocks), 3):
        hashes, heading, body = blocks[i], blocks[i + 1].strip(), blocks[i + 2]
        if hashes == "#":
            title = heading
            intro.append(body)
        else:
            sections.append({"heading": heading, "body": body})
    if pre.strip():
        intro.insert(0, pre)
    return title, "\n".join(intro), sections


def section_parts(body):
    meta = {k.lower(): v for k, v in COMMENT.findall(body)}
    m = FENCE.search(body)
    mermaid = m.group(1).strip() if m else None
    text = COMMENT.sub("", FENCE.sub("", body))
    bullets = [ln.strip()[2:].strip() for ln in text.splitlines() if re.match(r"\s*[-*]\s+", ln)]
    prose = " ".join(ln.strip() for ln in text.splitlines()
                     if ln.strip() and not re.match(r"\s*[-*]\s+", ln))
    return {"say": prose, "bullets": bullets, "mermaid": mermaid, "meta": meta}


def _focus(spec):
    steps = [[x.strip() for x in s.split(",") if x.strip()] for s in spec.split("|")]
    return [s for s in steps if s]


def build_plan(md, layout="landscape", style="explainer", llm=None, check_mermaid=None, log=print):
    title, intro, sections = parse(md)
    ip = section_parts(intro)
    scenes = [{"id": "title", "say": ip["say"] or title,
               "shot": {"type": "title", "title": title, "subtitle": ip["meta"].get("subtitle", "")}}]
    for k, sec in enumerate(sections, 1):
        p = section_parts(sec["body"])
        meta = p["meta"]
        say = p["say"] or (", ".join(p["bullets"]) if p["bullets"] else sec["heading"])
        if p["mermaid"]:
            shot = {"type": "mermaid", "heading": sec["heading"], "code": p["mermaid"]}
            if meta.get("focus"):
                shot["focus"] = _focus(meta["focus"])
        elif meta.get("broll"):
            shot = {"type": "broll", "prompt": meta["broll"]}
        elif meta.get("image"):
            shot = {"type": "image", "path": meta["image"]}
        elif p["bullets"]:
            shot = {"type": "bullets", "heading": sec["heading"], "items": p["bullets"]}
        else:
            shot = None
            if llm is not None and p["say"]:
                shot = llm_diagram(sec["heading"], p["say"], llm, check_mermaid, log)
            shot = shot or {"type": "title", "kicker": f"Part {k}", "title": sec["heading"]}
        sc = {"id": re.sub(r"[^a-z0-9]+", "_", sec["heading"].lower()).strip("_")[:24] or f"s{k}",
              "say": say, "shot": shot}
        if meta.get("badge"):
            sc["badge"] = meta["badge"]
        if meta.get("hold"):
            sc["hold"] = float(meta["hold"])
        scenes.append(sc)
    return {"title": title, "style": style, "layout": layout, "scenes": scenes,
            "source": {"planner": "explainer"}}


DIAGRAM_PROMPT = """You draw ONE small Mermaid flowchart that illustrates a paragraph of an explainer video.
Return ONLY JSON: {"mermaid": "flowchart LR\\n  a[\\"...\\"] --> b[\\"...\\"]", "focus": [["a"], ["b"]]}
Rules: 3-6 nodes, short labels (1-4 words) in double quotes, node ids lowercase letters only,
only `-->` arrows, no styling, no subgraphs. focus lists node ids in the order the narration mentions them."""


def llm_diagram(heading, text, llm, check_mermaid=None, log=print):
    def check(obj):
        code = str(obj.get("mermaid", "")).strip()
        if not re.match(r"(flowchart|graph)\s+(LR|TD|TB|RL|BT)\b", code):
            raise ValueError("mermaid must start with 'flowchart LR' or 'flowchart TD'")
        if check_mermaid and not check_mermaid(code):
            raise ValueError("mermaid code does not render")

    obj = llm.ask_json(DIAGRAM_PROMPT, f"Section: {heading}\nParagraph: {text}", check=check, tries=2)
    if not obj:
        return None
    log(f"  LLM diagram for '{heading}'")
    shot = {"type": "mermaid", "heading": heading, "code": obj["mermaid"].strip()}
    if isinstance(obj.get("focus"), list):
        shot["focus"] = [f if isinstance(f, list) else [str(f)] for f in obj["focus"]]
    return shot
