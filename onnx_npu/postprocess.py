"""
Clean up Neodragon clips: 2x upscale with Real-ESRGAN (anime/toon model) + motion-compensated
frame interpolation (24 -> 48 fps). CPU only, no basicsr needed.

  python onnx_npu/postprocess.py                       # all *_npu.mp4 in onnx_npu/videos
  python onnx_npu/postprocess.py onnx_npu/videos/toon_boy_npu.mp4 --no_interp

Writes  <name>_up.mp4   (1024x640 @ 24 fps)
        <name>_up48.mp4 (1024x640 @ 48 fps, interpolated)
"""
import argparse
import glob
import os
import subprocess
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_URL = ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/"
               "RealESRGAN_x4plus_anime_6B.pth")
WEIGHTS = os.path.join(os.path.dirname(HERE), "models", "RealESRGAN_x4plus_anime_6B.pth")


# ---- RRDBNet (same layout/parameter names as basicsr, so the official weights load) ----
class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf, gc=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_feat=64, num_block=6, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(3, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def load_model():
    if not os.path.exists(WEIGHTS):
        os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
        print(f"downloading {WEIGHTS_URL}", flush=True)
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS)
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    net = RRDBNet()
    net.load_state_dict(sd, strict=True)
    return net.eval()


@torch.no_grad()
def upscale(net, img, scale, tile=192, pad=12):
    """img: HxWx3 uint8 -> (scale*H)x(scale*W)x3 uint8. Tiled to keep RAM low."""
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0)
    _, _, H, W = x.shape
    out = torch.zeros(1, 3, H * 4, W * 4)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
            yb, xb = min(y1 + pad, H), min(x1 + pad, W)
            o = net(x[:, :, ya:yb, xa:xb])
            out[:, :, y0 * 4:y1 * 4, x0 * 4:x1 * 4] = \
                o[:, :, (y0 - ya) * 4:(y0 - ya + y1 - y0) * 4, (x0 - xa) * 4:(x0 - xa + x1 - x0) * 4]
    out = out.clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).numpy()
    if scale != 4:  # the anime model is x4; resize down to the requested scale
        out = np.asarray(Image.fromarray(out).resize((W * scale, H * scale), Image.LANCZOS))
    return out


def fast_upscale(net, img):
    """2x output at ~1/4 of the compute: run the x4 model on a half-size input."""
    h, w = img.shape[:2]
    half = np.asarray(Image.fromarray(img).resize((w // 2, h // 2), Image.LANCZOS))
    return upscale(net, half, 4)


def keep_awake():
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:  # noqa: BLE001
        pass


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--scale", type=int, default=2, choices=[2, 3, 4])
    ap.add_argument("--no_interp", action="store_true")
    ap.add_argument("--fps_out", type=int, default=48)
    ap.add_argument("--quality", action="store_true",
                    help="full-res input (best detail, ~4x slower). Default: fast mode")
    args = ap.parse_args()
    vids = args.videos or sorted(p for p in glob.glob(os.path.join(HERE, "videos", "*_npu.mp4")))
    import imageio.v2 as iio

    keep_awake()
    net = load_model()
    print(f"Real-ESRGAN anime 6B loaded | torch {torch.__version__} | threads {torch.get_num_threads()} | "
          f"{'quality' if args.quality else 'fast'} mode",
          flush=True)
    for v in vids:
        base = os.path.splitext(v)[0]
        rd = iio.get_reader(v, "ffmpeg")
        fps = rd.get_meta_data().get("fps", 24)
        frames = [f for f in rd]
        rd.close()
        t0 = time.time()
        up = []
        for i, f in enumerate(frames):
            img = np.asarray(f)[:, :, :3]
            if args.quality or args.scale != 2:
                up.append(upscale(net, img, args.scale))
            else:
                up.append(fast_upscale(net, img))
            if True:
                print(f"  {os.path.basename(v)}: frame {i+1}/{len(frames)} "
                      f"({(time.time()-t0)/(i+1):.1f}s/frame)", flush=True)
        out_up = base + "_up.mp4"
        w = iio.get_writer(out_up, "ffmpeg", fps=fps, codec="libx264", quality=9,
                           macro_block_size=16, pixelformat="yuv420p")
        for f in up:
            w.append_data(f)
        w.close()
        print(f"saved {out_up} ({up[0].shape[1]}x{up[0].shape[0]}, {len(up)} frames, "
              f"{time.time()-t0:.0f}s)", flush=True)
        if not args.no_interp:
            out48 = base + f"_up{args.fps_out}.mp4"
            cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", out_up, "-vf",
                   f"minterpolate=fps={args.fps_out}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
                   "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", out48]
            t1 = time.time()
            subprocess.run(cmd, check=True)
            print(f"saved {out48} ({time.time()-t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
