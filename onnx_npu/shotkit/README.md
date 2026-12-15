# shotkit: narrated explainer & cooking videos

Same machine, same idea as Cat Haiku, made general: **an idea becomes a JSON plan, and the plan becomes a video.**

```
outline.md / recipe.json / dish name
        │  planners/  (explainer.py, cooking.py; optional LLM on the NPU)
        ▼
   plan.json  ── one scene = narration ("say") + one picture ("shot") [+ badge]
        │  assemble.py
        ├─ 1. narration per scene (Windows voices / Piper)  → scene lengths follow the voice
        ├─ 2. picture per scene  (renderers/: title · bullets · mermaid · image · broll)
        ├─ 3. captions + badge
        └─ 4. cross-fades, narration track, ambient music ducked under the voice, captions.srt
        ▼
   episodes/<date>_<title>/<title>_<layout>.mp4
```

## Setup (once)

1. `.venv-qnn` already has everything Python needs (Pillow, numpy, imageio-ffmpeg).
2. Diagrams: install Node.js ARM64 (`winget install OpenJS.NodeJS.LTS`), then double-click
   **`onnx_npu\SETUP_MERMAID.cmd`**. It installs mermaid-cli and draws with Edge, so no Chrome download.
   Without it, diagram scenes show the Mermaid source as text, so the video still builds.
3. Voice: nothing to install (`--tts sapi`, Windows voices). List them in PowerShell:
   `Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).GetInstalledVoices().VoiceInfo.Name`
   For a nicer voice, use Piper: set `SHOTKIT_PIPER_MODEL=C:\voices\en_US-lessac-medium.onnx` and pass `--tts piper`.

## Use

```powershell
onnx_npu\MAKE_VIDEO.cmd                         # double-click: both examples as a test
onnx_npu\MAKE_VIDEO.cmd explainer --outline onnx_npu\shotkit\examples\hash_tables.md
onnx_npu\MAKE_VIDEO.cmd cooking --recipe onnx_npu\shotkit\examples\recipe_tofu_bowl.json --layout shorts
onnx_npu\MAKE_VIDEO.cmd cooking --dish "chana masala" --system tadka --plan_only   # LLM drafts, you edit
onnx_npu\MAKE_VIDEO.cmd render onnx_npu\shotkit\episodes\<ep>\plan.json --episode onnx_npu\shotkit\episodes\<ep>
onnx_npu\MAKE_VIDEO.cmd systems                 # list cooking systems
```

Useful flags: `--layout landscape|hd|shorts`, `--tts silent` (fast test), `--placeholder` (fake b-roll
instead of 10-minute Neodragon clips), `--no_music`, `--voice "Microsoft Zira Desktop"`, `--rate -1`,
`--plan_only` (stop after plan.json so you can edit it), `--episode <dir>` (re-render, re-using cached pieces).

**Workflow:** use `--plan_only`, edit `plan.json` (wording, shot types, focus order), then `render`.
Only what changed is re-rendered: narration is cached by text, diagrams by code, and Neodragon clips by
prompt in `shotkit/cache/broll/`, shared by all episodes.

## Writing an explainer

See `examples/hash_tables.md`. `#` = title (+ intro narration), each `##` = one scene. In a section:
the prose is the narration, a ```` ```mermaid ```` block is the picture,
`<!-- focus: a | b,c | d -->` reveals node ids step by step,
`<!-- badge: O(1) -->` adds a chip, and `<!-- broll: ... -->` / `<!-- image: pic.png -->` are other picture choices.
Bullet lists become the picture when there is no diagram. `--llm_diagrams` lets the NPU LLM sketch
flowcharts for bare sections; each one is test-rendered and rejected if mmdc can't draw it.

## Cooking in Systems

`planners/cooking.py` holds the systems (hot water, base + sauce + protein, stir-fry, steaming,
tadka, slow cook). Each one is a set of slots plus a shape (chain or merge). A recipe fills the slots,
and the code builds the same structure every time: title → system diagram, revealed slot by slot →
ingredients → steps (Neodragon b-roll, your photo, or a card, with a `12 min` badge) → swap-a-slot
diagram → outro. The LLM only drafts the small recipe JSON (`--dish`), which a 1.5B model can handle.

## Extending

| want | do |
|---|---|
| new look | add a style to `styles.py` (colours, fonts, Mermaid theme, music mood, b-roll prompt suffix) or pass `--style_file my.json` |
| new picture type | add `renderers/<name>.py` with `@renderer("<name>")`, import it in `renderers/__init__.py:load_all` |
| new cooking system | add an entry to `SYSTEMS` in `planners/cooking.py` |
| new series (e.g. Cat Haiku on shotkit) | a planner that returns a plan dict: see `planners/explainer.py` (~100 lines) |
| better voice | add a backend to `audio.BACKENDS` (a function `text, out_wav, voice, rate`) |
