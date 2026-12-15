# Cat Haiku generator

A 15-second toon cat video for one haiku, made entirely on the Snapdragon X laptop:

```
NPU LLM   ──► haiku + 3 shot prompts + music mood          (haiku_llm.py)
Neodragon ──► 1–2 two-second clips per haiku line          (../gen_video.py, DiT on NPU + CPU)
ffmpeg    ──► extend each shot to ~5.4 s, add the line,    (compose.py)
              cross-fade, title card
numpy     ──► procedural ambient pads + bells + wind + purr (ambient.py)
```

## Setup (once)

1. Everything runs in the existing `.venv-qnn` (numpy, Pillow, torch, imageio-ffmpeg are already there).
2. The haiku LLM runs on the **Hexagon NPU** (Hugging Face model → static ONNX → QNN fp16), no Ollama:
   ```powershell
   onnx_npu\EXPORT_LLM.cmd     # once: downloads Qwen/Qwen2.5-1.5B-Instruct, exports + verifies vs HF
   onnx_npu\NPU_LLM.cmd        # once: compiles NPU contexts, NPU-vs-CPU check, test haiku
   ```
   During a run the LLM lives in a child process (`llm/npu_llm.py serve`) that trims its memory after
   every reply and exits once the plan is written, so its RAM is back before Neodragon loads.
   Other choices: `--llm_url cpu-onnx` (same graphs on CPU), or any OpenAI-compatible server, e.g.
   `--llm_url http://localhost:11434/v1 --llm_model qwen2.5:7b` (Ollama). With no LLM it falls back to
   built-in haiku, so the pipeline still works. Details: `onnx_npu/llm/README.md`.

## Use

From the `neodragon` folder:

```powershell
# quick checks first (no Neodragon):
.\.venv-qnn\Scripts\python.exe onnx_npu\cat_haiku\cat_haiku.py --dry_run --theme "first snow"   # seconds
.\.venv-qnn\Scripts\python.exe onnx_npu\cat_haiku\cat_haiku.py --placeholder                   # ~1 min

# real episode (~30-60 min):
.\.venv-qnn\Scripts\python.exe onnx_npu\cat_haiku\cat_haiku.py --theme "first snow"
.\.venv-qnn\Scripts\python.exe onnx_npu\cat_haiku\cat_haiku.py --theme autumn --layout shorts --cat_image C:\cats\miso.png
.\.venv-qnn\Scripts\python.exe onnx_npu\cat_haiku\cat_haiku.py --haiku "plum petals drifting / a striped cat dreams in the sun / whiskers twitch, then still"
```

Or `onnx_npu\CAT_HAIKU.cmd [same options]`, and `onnx_npu\CAT_HAIKU_BATCH.cmd` for an overnight batch.

Output folder `onnx_npu\cat_haiku\episodes\<date>_<title>\`:

| file | |
|---|---|
| `<title>_<layout>.mp4` | the finished 15 s video (1280×800 landscape or 1080×1920 Shorts) |
| `plan.json` | haiku, shot prompts, loop modes, mood, seed, settings |
| `music.wav` | the ambient track |
| `youtube_description.txt` | title, haiku, AI disclosure, hashtags |
| `clips\` | Neodragon clips + their first/last frames |
| `work\` | per-shot intermediates, text cards |
| `logs\` | `cat_haiku.log` + one Neodragon log per clip |

## How a shot becomes ~5.4 s

Three shots, 0.6 s cross-fades: shot length = (15 + 2×0.6) / 3 = 5.4 s. The LLM picks per line:

| loop | Neodragon clips | ffmpeg | good for |
|---|---|---|---|
| `boomerang` | 1 | forward + reversed (end frames dropped) = seamless ~4 s loop, looped to 5.4 s | blink, breathing, tail swish, ear twitch, swaying grass |
| `slowmo` | 1 | slowed up to 2× with motion interpolation, last frame held | a falling petal, a yawn, light changing |
| `chain` | 2 | clip 2 starts from clip 1's **last frame**, concatenated (~4 s), slightly slowed | slow walk, drifting clouds |

`--max_clips` (default 4) caps Neodragon runs; extra `chain` shots are downgraded to `slowmo`.

## Consistent cat (recommended)

Give it your own cat stills: `--cat_image a.png --cat_image b.png --cat_image c.png` (one per line, reused
in order). This skips SSD-1B (faster) and keeps the character identical across shots and episodes.
16:10 images work best; others are centre-cropped (`--fit pad` keeps the whole image).
Without images: `--first_frames reuse` makes shot 1's generated frame the start of every shot.
`--cat "a small grey cat with a white chest"` is added to every prompt.

## Debugging / resuming

* Every stage is cached. Re-run an episode with `--episode <folder>`: finished clips are reused.
* `--rerender` redoes music + ffmpeg stages only (e.g. after changing compose.py or the text cards).
* Delete a clip in `clips\` (e.g. `s1c0_npu.mp4`) to regenerate just that one.
* A Neodragon failure names its log: `logs\s1c0.log` (same output as running gen_video.py by hand).
* Music alone: `python onnx_npu\cat_haiku\ambient.py test.wav --scale hirajoshi --purr`.

## Knobs

`--duration 15` · `--xfade 0.6` · `--layout landscape|shorts` · `--max_slow 2.0` · `--seed N` ·
`--no_safety` · music scales: major/minor pentatonic, dorian, lydian, aeolian, in_sen, hirajoshi.
