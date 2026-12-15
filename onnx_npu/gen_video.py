"""
Generate a Neodragon text-to-video clip on Snapdragon X.

  --dit npu : the 1.5B DiT runs on the Hexagon NPU (QNN, fp16 contexts compiled by
              bench_dit_ort.py); text encoders, SSD-1B first frame and VAE run on the CPU
              (native ARM64 PyTorch).
  --dit cpu : stock Neodragon, everything on the CPU (reference).

  python onnx_npu/gen_video.py --dit npu --prompt "A red fox trotting through fresh snow at sunrise"

Writes onnx_npu/videos/<name>_<dit>.mp4 (or .gif if no mp4 writer is available) + a timing JSON.
Uses Neodragon's own pipeline code (generate()); only the DiT forward is swapped.
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:  # the VAE only needs timm.layers.trunc_normal_ (weight init); shim it if timm is absent
    import timm.layers  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.join(HERE, "_shims"))

from neodragon.asymmetric_causal_video_vae import AsymmetricCausalVideoVAE  # noqa: E402
from neodragon.context_adapter import ContextAdapter  # noqa: E402
from neodragon.first_frame_gen import SSD1B_FirstFrameGeneratorPipeline  # noqa: E402
from neodragon.pyramid_mmdit import PyramidMMDiT  # noqa: E402
from neodragon.pyramid_scheduler import PyramidFlowMatchEulerDiscreteScheduler  # noqa: E402
from neodragon.text_encoder_bundle import TextEncoderBundle  # noqa: E402
from neodragon.utils.generation_utils import DEFAULT_PROMPT_MODIFIER, generate  # noqa: E402

HF_MODEL_ID = "Qualcomm-AI-Research/Neodragon"
SAFETY_ID = "CompVis/stable-diffusion-safety-checker"
T = {}


def tic(name):
    T[name] = time.time()


def toc(name):
    T[name] = time.time() - T[name]
    print(f"[time] {name}: {T[name]:.1f}s", flush=True)


class NpuDiT(torch.nn.Module):
    """Drop-in for PyramidMMDiT.forward: Python-side embedding + 18 ONNX block sessions.

    Calls that fit a loaded NPU bucket run on the Hexagon NPU (fp16). Longer calls
    (pyramid stage 2, up to 1840 image tokens, where the HTP output is wrong) run on the
    CPU with the exact fp32 dynamic-shape graphs, loaded lazily on first use."""

    def __init__(self, dit, onnx_dir, buckets):
        super().__init__()
        import onnxruntime as ort

        import bench_dit_ort as B
        from dit_core import STAGE_MAX_TOKENS

        self.ort, self.B, self.onnx_dir = ort, B, onnx_dir
        self.dit = dit
        del dit.transformer_blocks  # weights live in the ONNX graphs; free 1.4B params of RAM
        gc.collect()
        B.setup_qnn()
        self.run_opts = ort.RunOptions()
        self.run_opts.add_run_config_entry("qnn.perf_mode", "burst")
        self.nb = json.load(open(os.path.join(onnx_dir, "info.json")))["num_blocks"]
        self.sessions = {}
        for s in buckets:
            sess = [B.make_session(os.path.join(onnx_dir, f"block_{i:02d}_s{s}.onnx"), "qnn", 0,
                                   False)[0] for i in range(self.nb)]
            self.sessions[STAGE_MAX_TOKENS[s]] = sess
            print(f"NPU bucket {STAGE_MAX_TOKENS[s]} tokens: {self.nb} block contexts loaded",
                  flush=True)
        self.cpu_sessions = None
        self.calls, self.npu_time, self.cpu_time = 0, 0.0, 0.0

    def _cpu(self):
        if self.cpu_sessions is None:
            t0 = time.time()
            so = self.ort.SessionOptions()
            so.enable_cpu_mem_arena = False
            self.cpu_sessions = [
                self.ort.InferenceSession(os.path.join(self.onnx_dir, f"block_{i:02d}.onnx"), so,
                                          providers=["CPUExecutionProvider"])
                for i in range(self.nb)]
            print(f"CPU fp32 DiT blocks loaded for long calls ({time.time()-t0:.0f}s)", flush=True)
        return self.cpu_sessions

    @property
    def config(self):
        return self.dit.config

    @torch.no_grad()
    def forward(self, sample, encoder_hidden_states, encoder_attention_mask,
                pooled_projections, timestep_ratio):
        from dit_core import postprocess, prep_inputs

        sl = sample[0]
        n_img = sum(t.shape[2] * (t.shape[3] // 2) * (t.shape[4] // 2) for t in sl)
        fits = [b for b in self.sessions if b >= n_img]
        bucket = min(fits) if fits else None
        inp, meta = prep_inputs(self.dit, sl, encoder_hidden_states, encoder_attention_mask,
                                pooled_projections, timestep_ratio, pad_to=bucket)
        f = {k: v.numpy() for k, v in inp.items()}
        rest = {k: f[k] for k in ("temb", "bias", "cos", "sin")}
        x, c = f["x"], f["c"]
        if bucket is not None:
            sess, opts, where = self.sessions[bucket], self.run_opts, f"NPU bucket {bucket}"
        else:
            sess, opts, where = self._cpu(), None, "CPU fp32"
        t0 = time.perf_counter()
        for s in sess[:-1]:
            x, c = s.run(None, {"x": x, "c": c, **rest}, opts)
        y = sess[-1].run(None, {"x": x, "c": c, **rest}, opts)[0]
        dt = time.perf_counter() - t0
        self.calls += 1
        if bucket is not None:
            self.npu_time += dt
        else:
            self.cpu_time += dt
        print(f"    DiT call {self.calls}: {n_img} img tokens -> {where}, {dt*1000:.0f} ms", flush=True)
        out = postprocess(self.dit, torch.from_numpy(y), meta)
        return [out.to(sl[-1].dtype)]


def use_sequential_vae_decode(vae):
    """Decode frame by frame (the TAEHV decoder's own streaming mode) instead of all frames at
    once: the parallel path needs ~21 GB in fp32 for 49 frames and thrashed / OOMed on 16 GB."""
    import types

    import neodragon.asymmetric_causal_video_vae.decoder as D

    def forward(self, x):
        x = x.transpose(1, 2)
        x = D.apply_model_with_memblocks(self.blocks, x, parallel=False, show_progress_bar=True)
        x = x[:, self.frames_to_trim:]
        return x.transpose(1, 2)

    vae.decoder.forward = types.MethodType(forward, vae.decoder)


def load_first_frame(path, width, height, fit="crop"):
    """Load a user image as frame 1: RGB (alpha flattened on white), cropped or padded to the
    video's aspect ratio (Neodragon itself just stretches to width x height)."""
    from PIL import Image, ImageFilter, ImageOps

    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    out_w, out_h = width * 2, height * 2  # hand Neodragon a 2x image; it downsamples itself
    if fit == "pad":
        # whole image visible; fill the borders with a blurred stretch of the image
        canvas = img.resize((out_w, out_h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(24))
        fitted = ImageOps.contain(img, (out_w, out_h), Image.LANCZOS)
        canvas.paste(fitted, ((out_w - fitted.width) // 2, (out_h - fitted.height) // 2))
        return canvas
    return ImageOps.fit(img, (out_w, out_h), Image.LANCZOS, centering=(0.5, 0.5))


class FreeAfterUse:
    """Calls the text-encoder bundle for the (single) prompt, then drops it to free ~4 GB."""

    def __init__(self, teb):
        self.teb = teb

    def __call__(self, *a, **k):
        out = self.teb(*a, **k)
        self.teb = None
        gc.collect()
        print("text encoders freed after encoding the prompt", flush=True)
        return out


def save_video(frames, path_noext, fps):
    try:
        from diffusers.utils import export_to_video
        export_to_video(frames, path_noext + ".mp4", fps=fps)
        return path_noext + ".mp4"
    except Exception as e:  # noqa: BLE001
        print(f"mp4 export unavailable ({str(e)[:200]}), writing GIF", flush=True)
        frames[0].save(path_noext + ".gif", save_all=True, append_images=frames[1:],
                       duration=int(1000 / fps), loop=0)
        return path_noext + ".gif"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dit", choices=["npu", "cpu"], default="npu")
    ap.add_argument("--prompt", default="A red fox trotting through fresh snow at sunrise")
    ap.add_argument("--name", default="fox")
    ap.add_argument("--num_frames", type=int, default=49)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    # fp32: ARM64 PyTorch has no fast bf16 conv kernels (SSD-1B took ~24 min/step in bf16)
    ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp32"])
    ap.add_argument("--buckets", default="1",
                    help="NPU token buckets to load (1 = 760 tokens: stages 0+1; longer calls -> CPU fp32)")
    ap.add_argument("--no_safety", action="store_true")
    ap.add_argument("--first_frame", default=None,
                    help="your own first-frame image (PNG/JPG); skips SSD-1B. The prompt should "
                         "describe this image plus the motion you want.")
    ap.add_argument("--out_dir", default=None, help="output folder (default: onnx_npu/videos)")
    ap.add_argument("--fit", default="crop", choices=["crop", "pad"],
                    help="how to match the 16:10 frame: crop (fill) or pad (show whole image)")
    args = ap.parse_args()

    try:  # keep Windows from sleeping/throttling mid-render
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:  # noqa: BLE001
        pass
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    dev = torch.device("cpu")
    out_dir = args.out_dir or os.path.join(HERE, "videos")
    os.makedirs(out_dir, exist_ok=True)
    print(f"torch {torch.__version__} | threads {torch.get_num_threads()} | dit={args.dit} | "
          f"{args.num_frames} frames {args.height}x{args.width}", flush=True)

    from huggingface_hub import snapshot_download
    tic("download")
    root = snapshot_download(HF_MODEL_ID, cache_dir=os.path.join(REPO, "models", "hf_cache"),
                             ignore_patterns=["*multistep*", "*.fp16.safetensors"])
    if not args.no_safety:  # fetch the safety checker now, while the network is known to work
        try:
            snapshot_download(SAFETY_ID, cache_dir=os.path.join(REPO, "models", "hf_cache"))
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: could not fetch the safety checker ({str(e)[:150]})", flush=True)
    toc("download")

    # 1. first frame: the user's image, or SSD-1B (then free it)
    torch.manual_seed(args.seed)
    if args.first_frame:
        tic("first_frame")
        first = load_first_frame(args.first_frame, args.width, args.height, args.fit)
        toc("first_frame")
        print(f"using your first frame: {args.first_frame} ({args.fit})", flush=True)
    else:
        tic("load_ssd1b")
        ffg = SSD1B_FirstFrameGeneratorPipeline.from_pretrained(root, torch_dtype=dtype).to(dev)
        toc("load_ssd1b")
        tic("first_frame")
        first = ffg(prompt=args.prompt + DEFAULT_PROMPT_MODIFIER, num_images_per_prompt=1).images[0]
        toc("first_frame")
        del ffg
        gc.collect()
    first.save(os.path.join(out_dir, f"{args.name}_{args.dit}_first_frame.png"))

    # 2. video components
    tic("load_video_models")
    teb = TextEncoderBundle.from_pretrained(root, torch_dtype=dtype).to(dev)
    ca = ContextAdapter.from_pretrained(os.path.join(root, "context_adapter"), torch_dtype=dtype).to(dev)
    vae = AsymmetricCausalVideoVAE.from_pretrained(os.path.join(root, "causal_video_vae"),
                                                   torch_dtype=dtype).to(dev)
    dit = PyramidMMDiT.from_pretrained(os.path.join(root, "diffusion_transformer_320p"),
                                       torch_dtype=dtype).to(dev).eval()
    sched = PyramidFlowMatchEulerDiscreteScheduler()
    use_sequential_vae_decode(vae)
    if args.dit == "npu":
        dit = NpuDiT(dit, os.path.join(HERE, "dit_onnx"), [int(b) for b in args.buckets.split(",")])
        teb_ref = teb
        teb = FreeAfterUse(teb_ref)
        del teb_ref
    toc("load_video_models")

    # 3. generate (Neodragon's own hybrid recipe: 1 step per pyramid stage, no CFG)
    tic("generate_video")
    with torch.no_grad():
        frames = generate(
            text_encoder_bundle=teb, dit=dit, context_adapter=ca, vae=vae, scheduler=sched,
            prompt=args.prompt, image=first, height=args.height, width=args.width,
            num_frames=args.num_frames, num_inference_steps=[1, 1, 1],
            video_num_inference_steps=[1, 1, 1], do_classifier_free_guidance=False,
            guidance_scale=0.0, video_guidance_scale=0.0, frames_per_unit=1, num_stages=3,
            profile=True, device=dev, dtype=dtype,
        )
    toc("generate_video")
    npu_stats = ({"dit_calls": dit.calls, "dit_npu_s": dit.npu_time, "dit_cpu_s": dit.cpu_time}
                 if args.dit == "npu" else {})
    del teb, ca, vae, dit
    gc.collect()

    # 4. save first (so a finished clip is never lost), then the official safety check
    path = save_video(frames, os.path.join(out_dir, f"{args.name}_{args.dit}"), fps=24)
    print(f"saved {path} ({len(frames)} frames)", flush=True)
    # last frame as PNG, so another clip can continue from it (--first_frame)
    frames[-1].save(os.path.join(out_dir, f"{args.name}_{args.dit}_last_frame.png"))
    if not args.no_safety:
        from neodragon.safety_checker import (check_generated_video_safety,
                                              load_stable_diffusion_safety_checker)
        try:
            sc, fe = load_stable_diffusion_safety_checker(
                model_id=SAFETY_ID, device=dev, torch_dtype=dtype,
                cache_dir=os.path.join(REPO, "models", "hf_cache"))
        except Exception as e:  # noqa: BLE001
            sc = None
            print(f"WARNING: safety checker unavailable ({str(e)[:150]}); video kept unchecked",
                  flush=True)
        if sc is not None:
            unsafe, flags = check_generated_video_safety(generated_video=frames, safety_checker=sc,
                                                         feature_extractor=fe, device=dev,
                                                         torch_dtype=dtype, num_frames=1)
            if unsafe:
                os.remove(path)
                raise SystemExit(f"safety checker rejected the video (deleted): {flags}")
            print("safety check passed", flush=True)

    rec = {"dit": args.dit, "prompt": args.prompt, "first_frame_input": args.first_frame, "num_frames": args.num_frames,
           "resolution": f"{args.height}x{args.width}", "dtype": args.dtype, "file": path,
           "timings_s": T, "torch": torch.__version__, **npu_stats}
    with open(os.path.join(out_dir, f"{args.name}_{args.dit}_timings.json"), "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
