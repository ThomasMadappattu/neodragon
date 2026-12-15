# Neodragon on Snapdragon X: ONNX + Hexagon NPU

An experimental port of Qualcomm's [Neodragon](https://github.com/Qualcomm-AI-research/neodragon)
text-to-video model to a **Snapdragon X laptop (Windows 11 on ARM, 16 GB RAM)**. The diffusion
transformer runs on the **Hexagon NPU** through `onnxruntime-qnn`. Three small tools are built on top of it:

| Folder | What it is |
|---|---|
| `onnx_npu/` (this folder) | DiT → ONNX export, NPU/CPU benchmarks, quantization experiments, `gen_video.py` (full text-to-video on NPU + CPU), upscaling and frame interpolation |
| [`cat_haiku/`](cat_haiku/README.md) | 15-second toon cat clips: LLM haiku → shot plan → Neodragon clips → ffmpeg stitching with procedural ambient music |
| [`llm/`](llm/README.md) | A Hugging Face chat LLM (default Qwen2.5-1.5B-Instruct) exported to static ONNX and run on the NPU in fp16, as an Ollama replacement |
| [`shotkit/`](shotkit/README.md) | Narrated cooking and explainer videos from a JSON plan: Mermaid diagrams, Windows TTS, captions, music ducking, optional Neodragon b-roll |

> Status: research code. The benchmarks and both test videos below were produced on the hardware
> described. `cat_haiku` and `shotkit` were written afterwards and tested in a Linux container with
> placeholder clips (planning, ffmpeg composition, Mermaid rendering). `llm/` and the Windows-specific
> parts (QNN LLM, SAPI voices, Edge-driven Mermaid) have not yet had a full run on the laptop.

## Results

Hardware: Snapdragon X (X1 series, Hexagon V73 NPU), 16 GB RAM, Windows 11 ARM64,
onnxruntime 1.32 + onnxruntime-qnn 2.8 (plugin execution provider).

**One DiT call** = 18 transformer blocks, one denoising step, 128 text tokens plus image tokens
(stage 0: 520, stage 1: 760, stage 2: 1840 for the longest case):

| Backend | stage 0 | stage 1 | stage 2 | rel. error vs fp32 (s0 / s1 / s2) |
|---|---|---|---|---|
| CPU fp32 (ORT, native ARM64) | 1.85 s | 2.56 s | 8.02 s | 1e-6 / 4e-6 / 8e-7 |
| Hexagon NPU fp16 | 0.29 s | 0.40 s | 1.47 s | 1e-3 / 5e-3 / **6.3 (broken)** |
| Hexagon NPU w8a16 per-channel | 0.16 s | 0.25 s | 0.84 s | 0.15 / 0.10 / 1.1 |
| Hexagon NPU w8a16 per-tensor | 0.16 s | 0.25 s | 0.87 s | 0.20 / 0.40 / 1.0 |

A 49-frame clip needs 6 generated latent frames × 3 pyramid stages = **18 DiT calls**. Estimated DiT time per clip:

| Configuration | DiT per clip | Usable? |
|---|---|---|
| All CPU fp32 | ~75 s | yes, slow |
| All NPU fp16 | ~13 s | no: stage 2 output is wrong (fp16 overflow at 1840 tokens) |
| **NPU fp16 for stages 0–1, CPU fp32 for stage 2** (used by `gen_video.py`) | ~52 s | yes |
| NPU w8a16 | ~7.5 s | no: errors of 10–40 % already at stages 0–1 |

Chunked attention (`chunk_attention.py`, 4 query chunks) fixes stage 2 numerically on the CPU,
but on the NPU it was 3× slower per block, and compilation crashed when run concurrently.

**End to end** (`gen_video.py --dit npu`, 49 frames, 512×320, 24 fps, after the first download):

| Clip | SSD-1B first frame | load video models | DiT + VAE decode | total | DiT on NPU / CPU |
|---|---|---|---|---|---|
| `toon_boy_npu.mp4` | 246 s | 103 s | 269 s | **~10.5 min** | 5.6 s / 60.7 s |
| `fox_npu.mp4` (first run, colder caches) | 265 s | 162 s | 433 s | ~14.6 min | 11.1 s / 72.1 s |

**Takeaways:**
- The NPU is about 6× faster than the CPU on the DiT stages where fp16 holds up.
- Most of the end-to-end time is now in the CPU parts: the SSD-1B first frame (4 LCM steps, fp32), model loading, and VAE decode.
- Qualcomm's published ~6.7 s per clip relies on their own quantized toolchain and tuned kernels. This generic fp16 ONNX route doesn't come close, but the NPU speedup itself is real.

## Requirements

Step-by-step setup on a fresh laptop is in the [main README](../README.md#quick-start). In short:

- Snapdragon X laptop with Windows 11 ARM64, current Qualcomm NPU driver. 16 GB RAM is enough with the memory tricks below.
- ~40 GB free disk: model downloads, fp32 ONNX graphs (~6 GB per exported model) and NPU context binaries.
- Two Python environments, both in the repository root:
  - **`.venv`**: x64 Python (runs emulated) with torch, used **only for exporting** to ONNX, because
    the TorchScript ONNX exporter path was reliable there. Create it as in Neodragon's own setup, then:
    ```bat
    .venv\Scripts\python.exe -m pip install diffusers einops onnx huggingface_hub safetensors
    ```
  - **`.venv-qnn`**: **native ARM64** Python 3.13, used for everything that runs (NPU, CPU inference,
    video tools). No torch is needed on the NPU, but `gen_video.py` uses ARM64 torch (CPU) for SSD-1B,
    text encoders and the VAE.
    ```bat
    C:\path\to\arm64\python.exe -m venv .venv-qnn
    .venv-qnn\Scripts\python.exe -m pip install --upgrade pip
    .venv-qnn\Scripts\python.exe -m pip install -r onnx_npu\requirements-qnn.txt
    ```
- Optional: Node.js ARM64 + mermaid-cli for `shotkit` diagrams (`onnx_npu\SETUP_MERMAID.cmd`).

All launchers are `.cmd` files that `cd` to the repo root themselves, so they can be double-clicked
from Explorer. Logs go to `onnx_npu\logs\`.

## Usage

### 1. Export and benchmark the DiT

```bat
onnx_npu\RUN_ONNX_NPU.cmd      &rem setup check, export (validated vs. PyTorch), CPU + NPU benchmark
onnx_npu\NIGHT_RUN.cmd         &rem full matrix: NPU fp16, CPU fp32, w8a16 per-channel/per-tensor, Adreno GPU
.venv-qnn\Scripts\python.exe onnx_npu\summarize.py   &rem -> onnx_npu\logs\SUMMARY.md
```
`run_onnx_npu.ps1` creates `.venv-qnn` if it is missing; point it at your ARM64 Python with
`set ARM64_PYTHON=C:\path\to\python.exe` first.

Individual steps:
```bat
.venv\Scripts\python.exe     onnx_npu\export_dit_onnx.py                 &rem -> onnx_npu\dit_onnx\block_XX*.onnx
.venv-qnn\Scripts\python.exe onnx_npu\bench_dit_ort.py --ep qnn --stages 0,1
.venv-qnn\Scripts\python.exe onnx_npu\bench_dit_ort.py --ep cpu --stages 0,1,2
.venv-qnn\Scripts\python.exe onnx_npu\quantize_qdq.py --tag q8c --per_channel
.venv-qnn\Scripts\python.exe onnx_npu\bench_dit_ort.py --ep qnn --variant q8c
```

### 2. Generate a video

```bat
onnx_npu\MAKE_2S_VIDEO.cmd       &rem fox in the snow, 49 frames (~2 s)
onnx_npu\TOON_BOY.cmd            &rem toon-style test clip
onnx_npu\FIRST_FRAME_VIDEO.cmd my_drawing.png "a cat slowly blinking"   &rem or drag an image onto it

.venv-qnn\Scripts\python.exe onnx_npu\gen_video.py --dit npu --name cat ^
    --prompt "A cute cartoon cat slowly blinking, 3D animated movie style" --seed 7
```
Options: `--dit npu|cpu`, `--first_frame img.png --fit crop|pad` (skip SSD-1B, use your own image),
`--num_frames`, `--height/--width`, `--seed`, `--out_dir`, `--no_safety`, `--dtype fp32|bf16`
(keep fp32 on ARM64: bf16 convolutions are ~50× slower there).
Output: `<name>_<dit>.mp4`, plus first/last frame PNGs and a `_timings.json`. The last frame can seed
the next clip via `--first_frame`.

Post-processing (Real-ESRGAN anime 6B upscale + 48 fps motion interpolation):
```bat
.venv-qnn\Scripts\python.exe onnx_npu\postprocess.py onnx_npu\videos\toon_boy_npu.mp4 --scale 2
```

### 3. Tools built on it

```bat
onnx_npu\EXPORT_LLM.cmd    &rem once: Hugging Face LLM -> static ONNX (x64 .venv), checked against HF output
onnx_npu\NPU_LLM.cmd       &rem once: compile NPU contexts, NPU vs CPU check, test haiku
onnx_npu\CAT_HAIKU.cmd --theme "first snow" --layout shorts
onnx_npu\MAKE_VIDEO.cmd explainer --outline onnx_npu\shotkit\examples\hash_tables.md
onnx_npu\MAKE_VIDEO.cmd cooking --recipe onnx_npu\shotkit\examples\recipe_tofu_bowl.json --layout shorts
```
See each folder's README for details. Every LLM step also accepts any OpenAI-compatible endpoint
(Ollama, LM Studio, DeepInfra) through `--llm_url` / `--llm_model` / `--llm_key` or the matching
environment variables.

## How it works

- **Per-block export.** The 1.5B-parameter pyramidal MMDiT is exported as 18 separate transformer
  blocks (`dit_core.py` rewrites `JointTransformerBlock` for static shapes). Each block is one small
  ONNX graph and one QNN context, which keeps NPU compilation and memory manageable.
- **Static token buckets.** The NPU needs fixed shapes, so each stage is padded to a bucket
  (520 / 760 / 1840 image tokens + 128 text tokens). Padding tokens attend only to themselves through an
  additive attention bias, so outputs for real tokens are unchanged. `--buckets 1` (default) puts stages
  0 and 1 on the NPU in a single 760-token bucket.
- **≤ 4-D tensors.** RoPE is applied as interleaved cos/sin plus a 64×64 pair-swap matmul instead of
  5-D reshapes, which the HTP backend rejects.
- **QNN plugin EP.** `onnxruntime-qnn` 2.x is a plugin (`register_execution_provider_library` +
  `add_provider_for_devices`), not a built-in provider. See `bench_dit_ort.setup_qnn()`. fp16 runs via
  `enable_htp_fp16_precision`, and compiled contexts are cached next to each graph (`*_qnn_ctx.onnx` +
  `.bin`), so only the first run compiles.
- **Stage 2 on the CPU.** At 1840 tokens the fp16 attention overflows on the HTP, so `gen_video.py` runs
  those calls with fp32 ONNX sessions on the CPU, created lazily and freed after use.
- **Fitting in 16 GB.** The pipeline:
  - frees the text encoders right after the prompt is encoded
  - decodes the VAE sequentially instead of in parallel (the parallel decode peaked at 21 GB)
  - saves the video before the safety check
  - keeps Windows awake (`SetThreadExecutionState`) during long runs
  - runs heavy steps (the NPU LLM, each Neodragon clip) as child processes, so their RAM returns to the OS when they exit
- `_shims/timm` provides the single `timm` function Neodragon imports, so `timm` isn't needed on ARM64.

## Files

| File | Purpose |
|---|---|
| `dit_core.py` | Static-shape block core, input prep (padding, bias, RoPE tables), output split |
| `export_dit_onnx.py` | Validates the core against the original DiT, exports `dit_onnx/block_XX[_sN].onnx` + test cases |
| `bench_dit_ort.py` | Per-block streaming benchmark on CPU / NPU / GPU; QNN setup and context caching (also used by `gen_video.py` and `llm/`) |
| `quantize_qdq.py` | w8a16 QDQ quantization (per-channel / per-tensor) for the NPU |
| `chunk_attention.py` | Graph surgery: split attention into query chunks (stage-2 overflow experiment) |
| `summarize.py` | Builds `logs/SUMMARY.md` from `logs/results.jsonl` |
| `gen_video.py` | Full text-to-video: SSD-1B first frame → DiT (NPU + CPU) → VAE → mp4 |
| `postprocess.py` | Real-ESRGAN anime upscaling + ffmpeg `minterpolate` |
| `*.cmd` / `*.ps1` | Double-click launchers; `NIGHT_RUN`, `VIDEO*_JOB`, `FIX_JOB`, `FINAL_JOB` are the batch jobs used for the measurements above |
| `CLEANUP_BENCH_FILES.cmd` | Deletes quantized graphs and NPU caches from the benchmark to free disk |

Generated data is not committed (see `.gitignore`): `dit_onnx/`, `videos/`, `logs/`, `models/`,
`llm/models/`, episode folders and caches.

## Known issues

- **NPU context binaries are chip-specific.** Contexts compiled on X1 (Hexagon V73) won't load on
  X2 (V81). Delete `*_qnn_ctx*` files after moving to another machine. The ONNX graphs themselves are portable.
- Stage 2 cannot run on the NPU in fp16 (see Results). A newer QNN release or chip may change that.
  Re-run `NIGHT_RUN.cmd` to check.
- Adreno GPU via QNN was slower than the NPU (~1 s per stage-0 call) and was not pursued.
- Video quality: 512×320 with motion smear and some face drift. Gentle motion, a static camera and your
  own first frame (`--first_frame`) work best.

## License

Code in `onnx_npu/` is released under the [MIT license](LICENSE). It builds on the upstream Neodragon
code, which stays under Qualcomm's BSD-3-Clause-Clear license ([`../LICENSE.txt`](../LICENSE.txt)).
Model weights (Neodragon, SSD-1B, text encoders, Qwen, Real-ESRGAN) are downloaded at run time under
their own licenses and are not part of this repository.
