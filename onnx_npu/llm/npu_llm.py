"""
Local chat LLM on the Snapdragon Hexagon NPU (onnxruntime + QNN HTP, fp16), no torch, no Ollama.

Run with the ARM64 venv (onnxruntime-qnn plugin):

  compile once (builds fp16 QNN contexts next to the graphs, a few minutes):
    .venv-qnn\\Scripts\\python.exe onnx_npu\\llm\\npu_llm.py compile [--model qwen2.5-1.5b-instruct] [--prune]
  one question:
    .venv-qnn\\Scripts\\python.exe onnx_npu\\llm\\npu_llm.py chat "write a haiku about a cat"
  NPU vs CPU accuracy check (fp16 overflow shows up here):
    .venv-qnn\\Scripts\\python.exe onnx_npu\\llm\\npu_llm.py check
  worker for other programs (JSON lines on stdin; replies on stdout prefixed with @@NPU_LLM@@):
    .venv-qnn\\Scripts\\python.exe onnx_npu\\llm\\npu_llm.py serve

Memory: after every reply is written the KV cache is reset and the process working set is
trimmed (gc + Win32 EmptyWorkingSet), and `serve` callers are expected to quit the worker as
soon as they are done, so all of its RAM goes back to Windows before the video model loads.
"""
import argparse
import ctypes
import gc
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # onnx_npu (bench_dit_ort.py lives there)
sys.path.insert(0, ROOT)
MODELS = os.path.join(HERE, "models")
DEFAULT_MODEL = "qwen2.5-1.5b-instruct"
MARK = "@@NPU_LLM@@ "


def err(*a):
    print(*a, file=sys.stderr, flush=True)


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:  # noqa: BLE001
        return float("nan")


def trim_memory():
    """Give freed pages back to the OS now instead of whenever Windows feels like it."""
    gc.collect()
    if os.name == "nt":
        try:
            psapi = ctypes.WinDLL("psapi")
            psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            psapi.EmptyWorkingSet(ctypes.c_void_p(-1))  # -1 = current process pseudo-handle
        except Exception:  # noqa: BLE001
            pass


def keep_awake():
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except Exception:  # noqa: BLE001
            pass


def model_dir(name):
    d = name if os.path.isdir(name) else os.path.join(MODELS, name)
    if not os.path.exists(os.path.join(d, "meta.json")):
        raise FileNotFoundError(f"no exported model in {d} - run onnx_npu\\llm\\export_llm_onnx.py first "
                                f"(or EXPORT_LLM.cmd)")
    return d


class NpuLLM:
    def __init__(self, name=DEFAULT_MODEL, device="npu", log=err):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.ort, self.log, self.device = ort, log, device
        self.dir = model_dir(name)
        self.meta = m = json.load(open(os.path.join(self.dir, "meta.json")))
        self.C, self.KVH, self.hd = m["ctx"], m["kv_heads"], m["head_dim"]
        self.spans = m["spans"]
        self.inv_freq = np.asarray(m["inv_freq"], np.float64)
        self.scaling = float(m.get("attention_scaling", 1.0))
        self.neg = np.float32(m.get("mask_neg", -1e4))
        self.eos = set(m["eos_ids"])
        self.tok = AutoTokenizer.from_pretrained(os.path.join(self.dir, "tokenizer"))
        self.embed = np.load(os.path.join(self.dir, "embed.npy"), mmap_mode="r")  # fp16, paged on demand

        t0 = time.time()
        self.run_opts = ort.RunOptions()
        if device == "npu":
            import bench_dit_ort as B
            B.setup_qnn()
            self.run_opts.add_run_config_entry("qnn.perf_mode", "burst")
        self.chunks, how = [], set()
        for ci in range(len(self.spans)):
            s, h = self._session(f"chunk_{ci:02d}.onnx")
            self.chunks.append(s)
            how.add(h)
            log(f"  chunk_{ci:02d}: {h} ({time.time()-t0:.0f}s)")
        self.head, h = self._session("head.onnx")
        how.add(h)
        self.out_names = [[o.name for o in s.get_outputs()] for s in self.chunks]
        self.k = [np.zeros((1, self.KVH, self.C, self.hd), np.float32) for _ in range(m["layers"])]
        self.v = [np.zeros((1, self.KVH, self.C, self.hd), np.float32) for _ in range(m["layers"])]
        log(f"{m['model_id']} on {device.upper()}: {len(self.chunks)} chunks + head "
            f"({'/'.join(sorted(how))}) in {time.time()-t0:.0f}s, ctx {self.C}, RSS {rss_mb():.0f} MB")

    def _session(self, fname):
        path = os.path.join(self.dir, fname)
        if self.device == "npu":
            import bench_dit_ort as B
            sess, how = B.make_session(path, "qnn", 0, False)
            return sess, how
        so = self.ort.SessionOptions()
        so.log_severity_level = 3
        so.enable_cpu_mem_arena = False
        return self.ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]), "cpu fp32"

    # ------------------------------------------------------------------ one token
    def step(self, token, pos):
        """Feed one token at position `pos`; returns logits [V] (float32)."""
        if pos >= self.C:
            raise RuntimeError(f"context full ({self.C} tokens)")
        f = pos * self.inv_freq
        emb = np.concatenate([f, f])
        cos = (np.cos(emb) * self.scaling).astype(np.float32).reshape(1, 1, 1, -1)
        sin = (np.sin(emb) * self.scaling).astype(np.float32).reshape(1, 1, 1, -1)
        mask = np.full((1, 1, 1, self.C + 1), self.neg, np.float32)
        mask[..., :pos] = 0
        mask[..., self.C] = 0
        h = np.asarray(self.embed[token], np.float32).reshape(1, 1, -1)
        for sess, names, (a, b) in zip(self.chunks, self.out_names, self.spans):
            feeds = {"h": h, "cos": cos, "sin": sin, "mask": mask}
            for j, l in enumerate(range(a, b)):
                feeds[f"past_k_{j}"] = self.k[l]
                feeds[f"past_v_{j}"] = self.v[l]
            outs = dict(zip(names, sess.run(None, feeds, self.run_opts)))
            h = outs["h_out"]
            for j, l in enumerate(range(a, b)):
                self.k[l][:, :, pos, :] = outs[f"new_k_{j}"][:, :, 0, :]
                self.v[l][:, :, pos, :] = outs[f"new_v_{j}"][:, :, 0, :]
        return self.head.run(None, {"h": h}, self.run_opts)[0][0]

    # ------------------------------------------------------------------ sampling
    @staticmethod
    def sample(logits, rng, temperature, top_p, top_k, seen, rep_penalty):
        x = logits.astype(np.float64)
        if not np.all(np.isfinite(x)):
            raise RuntimeError("non-finite logits (fp16 overflow on the NPU?) - run `npu_llm.py check`")
        if rep_penalty and rep_penalty != 1.0 and seen:
            idx = np.fromiter(seen, np.int64)
            x[idx] = np.where(x[idx] > 0, x[idx] / rep_penalty, x[idx] * rep_penalty)
        if temperature <= 0:
            return int(x.argmax())
        x = x / temperature
        if top_k and top_k < x.size:
            cut = np.partition(x, -top_k)[-top_k]
            x[x < cut] = -np.inf
        p = np.exp(x - x.max())
        p /= p.sum()
        if 0 < top_p < 1:
            order = np.argsort(-p)
            cum = np.cumsum(p[order])
            keep = order[: int(np.searchsorted(cum, top_p)) + 1]
            q = np.zeros_like(p)
            q[keep] = p[keep]
            p = q / q.sum()
        return int(rng.choice(p.size, p=p))

    def generate(self, ids, max_new_tokens=400, temperature=0.8, top_p=0.95, top_k=50,
                 rep_penalty=1.0, seed=None, stream=None):
        rng = np.random.default_rng(seed)
        max_new_tokens = min(max_new_tokens, self.C - len(ids))
        if max_new_tokens <= 0:
            raise RuntimeError(f"prompt is {len(ids)} tokens, context is only {self.C}")
        t0 = time.time()
        logits = None
        for pos, t in enumerate(ids):  # prefill = one decode step per prompt token
            logits = self.step(int(t), pos)
        t1 = time.time()
        out, seen = [], set()  # penalty only on generated tokens (prompt JSON keys must stay cheap)
        for i in range(max_new_tokens):
            t = self.sample(logits, rng, temperature, top_p, top_k, seen, rep_penalty)
            if t in self.eos:
                break
            out.append(t)
            seen.add(t)
            if stream:
                stream(self.tok.decode([t]))
            logits = self.step(t, len(ids) + i)
        t2 = time.time()
        stats = {"prompt_tokens": len(ids), "new_tokens": len(out),
                 "prefill_s": round(t1 - t0, 2), "decode_s": round(t2 - t1, 2),
                 "prefill_tok_s": round(len(ids) / max(t1 - t0, 1e-9), 1),
                 "decode_tok_s": round(len(out) / max(t2 - t1, 1e-9), 1)}
        return out, stats

    def chat(self, messages, **kw):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        ids = self.tok.encode(text, add_special_tokens=False)
        out, stats = self.generate(ids, **kw)
        reply = self.tok.decode(out, skip_special_tokens=True).strip()
        self.reset()
        return reply, stats

    def reset(self):
        """Old cache entries are masked out anyway; zero them so nothing leaks between replies."""
        for a in self.k + self.v:
            a.fill(0)
        trim_memory()

    def close(self):
        self.chunks = self.head = self.k = self.v = self.embed = None
        trim_memory()


# ---------------------------------------------------------------------- commands
GEN_KEYS = ("max_new_tokens", "temperature", "top_p", "top_k", "rep_penalty", "seed")


def cmd_compile(a):
    llm = NpuLLM(a.model, "npu")
    reply, st = llm.chat([{"role": "user", "content": "Say hello in five words."}],
                         max_new_tokens=16, temperature=0)
    err(f"smoke test: {reply!r}  {st}")
    d = llm.dir
    llm.close()
    if a.prune:
        n = 0
        for f in os.listdir(d):
            if (f.startswith(("chunk_", "head")) and (f.endswith(".onnx") or f.endswith(".onnx.data"))
                    and "_ctx" not in f):
                os.remove(os.path.join(d, f))
                n += 1
        err(f"pruned {n} fp32 graph files (NPU contexts kept; `check` / --device cpu need a re-export)")


def cmd_chat(a):
    llm = NpuLLM(a.model, a.device)
    msgs = ([{"role": "system", "content": a.system}] if a.system else []) + \
           [{"role": "user", "content": a.prompt}]
    reply, st = llm.chat(msgs, max_new_tokens=a.max_new_tokens, temperature=a.temperature,
                         top_p=a.top_p, seed=a.seed,
                         stream=lambda s: print(s, end="", flush=True))
    print()
    err(f"{st}  RSS {rss_mb():.0f} MB")
    llm.close()


def cmd_check(a):
    """Prefill one prompt on CPU (fp32) and NPU (fp16), compare logits + greedy continuation."""
    msgs = [{"role": "system", "content": "You are a haiku poet."},
            {"role": "user", "content": "Write a haiku about a cat watching first snow. Reply as JSON."}]
    res = {}
    for dev in ("cpu", "npu"):
        llm = NpuLLM(a.model, dev)
        text = llm.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        ids = llm.tok.encode(text, add_special_tokens=False)
        logits = None
        for pos, t in enumerate(ids):
            logits = llm.step(int(t), pos)
        first = logits.copy()
        llm.reset()
        out, st = llm.generate(ids, max_new_tokens=a.tokens, temperature=0)
        res[dev] = (first, out, llm.tok.decode(out))
        err(f"[{dev}] {st}\n[{dev}] {res[dev][2]!r}")
        llm.close()
        del llm
        trim_memory()
    c, n = res["cpu"][0], res["npu"][0]
    finite = bool(np.all(np.isfinite(n)))
    rel = float(np.abs(c - n).max() / (np.abs(c).max() + 1e-9)) if finite else float("inf")
    same = sum(x == y for x, y in zip(res["cpu"][1], res["npu"][1]))
    err(f"first-token logits: finite={finite} max rel err {rel:.3g}, "
        f"argmax cpu={int(c.argmax())} npu={int(n.argmax()) if finite else '-'}; "
        f"greedy tokens identical before divergence: {same}/{len(res['cpu'][1])}")
    err("OK" if finite and int(c.argmax()) == int(n.argmax()) else
        "NPU output differs - try another model (e.g. SmolLM2 / Llama-3.2) or --device cpu")


def cmd_serve(a):
    """JSON lines in: {"messages": [...], "temperature": .., "max_new_tokens": .., "seed": ..}
                      {"cmd": "quit"}
       JSON lines out (stdout, prefixed with MARK): {"content": "...", "stats": {...}} or {"error": "..."}"""
    try:
        llm = NpuLLM(a.model, a.device)
    except Exception as e:  # noqa: BLE001
        print(MARK + json.dumps({"error": f"load failed: {e}"}), flush=True)
        return
    print(MARK + json.dumps({"ready": True, "model": llm.meta["model_id"], "device": a.device}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            kw = {k: req[k] for k in GEN_KEYS if k in req}
            reply, st = llm.chat(req["messages"], **kw)  # chat() resets cache + trims afterwards
            resp = {"content": reply, "stats": st}
        except Exception as e:  # noqa: BLE001
            resp = {"error": f"{type(e).__name__}: {e}"}
            llm.reset()
        print(MARK + json.dumps(resp, ensure_ascii=False), flush=True)
        trim_memory()  # flush after each write
        err(f"npu_llm: reply written, RSS {rss_mb():.0f} MB")
    llm.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["compile", "chat", "check", "serve"])
    ap.add_argument("prompt", nargs="?", default="Write a haiku about a cat in the rain.")
    ap.add_argument("--model", default=os.environ.get("NPU_LLM_MODEL", DEFAULT_MODEL),
                    help="folder name under onnx_npu/llm/models or a path")
    ap.add_argument("--device", choices=["npu", "cpu"], default="npu")
    ap.add_argument("--system", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tokens", type=int, default=24, help="check: greedy tokens to compare")
    ap.add_argument("--prune", action="store_true", help="compile: delete fp32 graphs afterwards")
    a = ap.parse_args()
    keep_awake()
    if a.cmd == "serve":  # keep stdout clean for the protocol: our logs go to stderr
        sys.stdout.reconfigure(encoding="utf-8")
    {"compile": cmd_compile, "chat": cmd_chat, "check": cmd_check, "serve": cmd_serve}[a.cmd](a)


if __name__ == "__main__":
    main()
