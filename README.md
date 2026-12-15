<div align="center">
  <img src="assets/Neodragon_title.jpg" alt="Neodragon"/>

  <h1>Neodragon on Snapdragon X laptops</h1>

  Text-to-video on a Windows on ARM laptop, with the diffusion transformer running on the <b>Hexagon NPU</b>.
</div>

This is a fork of Qualcomm AI Research's [Neodragon](https://github.com/Qualcomm-AI-research/neodragon)
(*Mobile Video Generation Using Diffusion Transformer*, ICLR 2026). The original project targets CUDA GPUs
and Qualcomm's own mobile toolchain. This fork adds **[`onnx_npu/`](onnx_npu/README.md)**, which runs
Neodragon on an ordinary **Snapdragon X laptop (Windows 11 ARM64, 16 GB RAM)**:

- the diffusion transformer (DiT) is exported to ONNX and runs on the **Hexagon NPU** through ONNX Runtime's QNN execution provider
- a complete text-to-video script, `gen_video.py`: first frame → DiT on NPU + CPU → VAE → mp4
- benchmarks of NPU vs CPU, fp16 vs int8, with the scripts to reproduce them
- tools built on it: **Cat Haiku** (short toon cat clips), an **NPU chat LLM** (Ollama replacement), and **shotkit** (narrated cooking and explainer videos)

The original README (paper, model card, CUDA usage, VBench numbers) is now in [`neodragon/README.md`](neodragon/README.md).

## What to expect

Measured on a Snapdragon X (X1 series, Hexagon V73 NPU) laptop with 16 GB RAM:

| | Time |
|---|---|
| One DiT call, stage 0 / 1 / 2, **NPU fp16** | 0.29 s / 0.40 s / 1.47 s* |
| One DiT call, stage 0 / 1 / 2, **CPU fp32** | 1.85 s / 2.56 s / 8.02 s |
| DiT for one 49-frame clip (NPU for stages 0–1, CPU for stage 2) | ~52 s estimated, 66–83 s measured |
| **Whole 2-second clip** (49 frames, 512×320, 24 fps): first frame + model loading + DiT + VAE decode | **~10–15 min** |

\* fp16 stage 2 runs fast but produces wrong output (attention overflows at 1840 tokens), so `gen_video.py` runs stage 2 on the CPU.

The NPU is about **6× faster than the CPU** for the transformer. Most of the remaining time is CPU work:
the SSD-1B first frame, model loading and VAE decoding. Qualcomm reports ~6.7 s per clip using their own
quantized toolchain on phones, and a generic fp16 ONNX route on a laptop doesn't come close. Output is
512×320 with some motion smear. Gentle motion, a static camera and toon styles work best.
Full numbers and methodology: [`onnx_npu/README.md`](onnx_npu/README.md#results).

## Quick start

Everything below runs in a normal **Command Prompt** opened in the repository folder. Every step also
has a `.cmd` launcher in `onnx_npu\` that you can double-click in File Explorer.

### 0. Prerequisites

- A Snapdragon X laptop with **Windows 11 ARM64**, fully updated (Windows Update ships the Qualcomm NPU driver).
- **~40 GB free disk** for model downloads, ONNX graphs (~6 GB), NPU caches and videos.
- **Git** for Windows.
- **Two Pythons, both 3.13**, from [python.org](https://www.python.org/downloads/windows/):
  - the **ARM64** installer: native, runs everything (NPU, inference, video tools)
  - the **64-bit (x64)** installer: runs emulated, used **only once** to export the model to ONNX,
    where x64 PyTorch's ONNX exporter is the reliable path

  Check both are installed with `py -0p`. ARM64 shows up as `-V:3.13-arm64`, x64 as `-V:3.13`.

### 1. Clone

```bat
git clone https://github.com/YOUR_USERNAME/neodragon.git
cd neodragon
```

### 2. Create the two environments

```bat
rem export environment (x64, emulated)
py -V:3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install diffusers==0.34.0 "transformers>=4.46,<5" accelerate einops sentencepiece safetensors huggingface_hub onnx timm

rem runtime environment (native ARM64)
py -V:3.13-arm64 -m venv .venv-qnn
.venv-qnn\Scripts\python.exe -m pip install --upgrade pip
.venv-qnn\Scripts\python.exe -m pip install -r onnx_npu\requirements-qnn.txt
```

Check that the NPU is visible:
```bat
.venv-qnn\Scripts\python.exe -c "import sys; sys.path.insert(0, 'onnx_npu'); import bench_dit_ort as B; B.setup_qnn(); print('QNN devices:', list(B.QNN['devices']))"
```

### 3. Export the transformer to ONNX (once)

```bat
.venv\Scripts\python.exe onnx_npu\export_dit_onnx.py
```
This downloads Neodragon from Hugging Face, checks the rewritten blocks against the original model
(relative error ~1e-7), and writes 18 per-block graphs to `onnx_npu\dit_onnx\`.
It runs under x64 emulation, so give it time. `onnx_npu\RUN_ONNX_NPU.cmd` runs this export and both benchmarks in one go.

### 4. Make your first video

```bat
.venv-qnn\Scripts\python.exe onnx_npu\gen_video.py --dit npu --name cat --prompt "A cute cartoon cat slowly blinking and swishing its tail, 3D animated movie style, soft warm light"
```
The video lands in `onnx_npu\videos\cat_npu.mp4`, along with the first and last frames and a timings file.
The **first run is slow**: it downloads SSD-1B and the text encoders, and compiles one NPU context per
transformer block. Later runs reuse the compiled contexts.

Use your own picture as the first frame (skips SSD-1B and gives you control over the look):
```bat
.venv-qnn\Scripts\python.exe onnx_npu\gen_video.py --dit npu --name mycat --first_frame my_cat.png --fit crop --prompt "the cat slowly blinks"
```
Or drag an image onto `onnx_npu\FIRST_FRAME_VIDEO.cmd`. Chain clips by passing the previous clip's
`*_last_frame.png` as the next `--first_frame`.

### 5. Optional: upscale and smooth

```bat
.venv-qnn\Scripts\python.exe onnx_npu\postprocess.py onnx_npu\videos\cat_npu.mp4 --scale 2
```
Real-ESRGAN (anime model) upscaling plus 48 fps frame interpolation → `cat_npu_up.mp4`, `cat_npu_up48.mp4`.

### 6. Optional: the tools

| Tool | One-time setup | Run |
|---|---|---|
| [NPU chat LLM](onnx_npu/llm/README.md) | `onnx_npu\EXPORT_LLM.cmd`, then `onnx_npu\NPU_LLM.cmd` | `.venv-qnn\Scripts\python.exe onnx_npu\llm\npu_llm.py chat "write a haiku about rain"` |
| [Cat Haiku](onnx_npu/cat_haiku/README.md) | the NPU LLM (or any OpenAI-compatible server) | `onnx_npu\CAT_HAIKU.cmd --theme "first snow" --layout shorts` |
| [shotkit](onnx_npu/shotkit/README.md) | Node.js ARM64, then `onnx_npu\SETUP_MERMAID.cmd` | `onnx_npu\MAKE_VIDEO.cmd explainer --outline onnx_npu\shotkit\examples\hash_tables.md` |

## Tips for Snapdragon X laptops

- **Plug in and use Best performance mode** (Settings → System → Power & battery). On battery the NPU
  and CPU clock down a lot.
- **Close other apps.** 16 GB works, but only just: the scripts free each model as soon as it's done
  and decode the VAE one chunk at a time. A browser with many tabs can still push it into swapping.
- **Keep fp32 for the CPU parts.** The default `--dtype fp32` is right: bf16 convolutions on ARM64
  CPUs are about 50× slower.
- **Long runs don't need babysitting.** Scripts keep Windows awake while running and write logs to `onnx_npu\logs\`.
- **Run one NPU job at a time.** Parallel NPU compiles have crashed.
- **New laptop or chip (e.g. Snapdragon X2)?** Copy the repo, rebuild both venvs, and delete
  `onnx_npu\dit_onnx\*_qnn_ctx*`. The compiled NPU contexts are tied to the chip, but the ONNX graphs are not.
  X2 is untested so far.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `QNNExecutionProvider` not in `get_available_providers()` | Expected: `onnxruntime-qnn` 2.x is a plugin and is registered at runtime by `bench_dit_ort.setup_qnn()`. Check the "Check that the NPU is visible" command above. |
| `Failed to write context cache file` | Disk is full. Free space (`onnx_npu\CLEANUP_BENCH_FILES.cmd` removes benchmark leftovers). |
| A compiled context won't load after an update or on another machine | Delete `onnx_npu\dit_onnx\*_qnn_ctx*`. The next run recompiles. |
| Out of memory / heavy swapping during VAE decode | Close other apps; make sure you're on the current `gen_video.py` (it decodes the VAE sequentially). |
| Safety checker download fails (`WinError 1314`) | Hugging Face can't create symlinks: enable Windows Developer Mode, or add `--no_safety`. The video is saved before the check either way. |
| Very slow first frame (minutes per step) | You're running bf16 on the CPU. Use the default `--dtype fp32`. |

## Repository layout

```
neodragon/            upstream Neodragon package (unchanged) + original README
scripts/, docker/     upstream CUDA inference scripts and Docker setup
prompts/, assets/     upstream prompt lists and images
onnx_npu/             Snapdragon X port (this fork, MIT)
  gen_video.py        text-to-video on NPU + CPU
  export_dit_onnx.py, dit_core.py, bench_dit_ort.py, quantize_qdq.py, chunk_attention.py
  postprocess.py      upscaling + interpolation
  llm/                Hugging Face LLM on the NPU
  cat_haiku/          Cat Haiku generator
  shotkit/            narrated cooking / explainer videos
  *.cmd               double-click launchers
```

To use the original CUDA pipeline on a machine with an NVIDIA GPU, follow [`neodragon/README.md`](neodragon/README.md).

## License and credits

- Neodragon, its code and models are by **Qualcomm AI Research**, under the
  [BSD-3-Clause-Clear license](LICENSE.txt). If you use the model, please cite the paper
  (BibTeX in [`neodragon/README.md`](neodragon/README.md)).
- Everything in [`onnx_npu/`](onnx_npu/) is by Sandeep Mathew, under the [MIT license](onnx_npu/LICENSE).
- Model weights downloaded at run time (Neodragon, SSD-1B, text encoders, Qwen, Real-ESRGAN) keep their own licenses.
