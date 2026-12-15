"""
Haiku + shot planning with a local LLM.
  npu        (default) Hugging Face model on the Snapdragon NPU via onnx_npu/llm/npu_llm.py,
             run as a child process that exits after planning -> all its RAM is returned
             before Neodragon loads. model = folder under onnx_npu/llm/models
Or any OpenAI-compatible endpoint:
  Ollama     http://localhost:11434/v1   (model e.g. "llama3.2", "qwen2.5:7b", "gemma3")
  LM Studio  http://localhost:1234/v1
  llama.cpp  http://localhost:8080/v1    (llama-server)
Falls back to built-in haiku + a rule-based shot plan if no LLM answers.
"""
import json
import os
import random
import re
import subprocess
import sys
import urllib.error
import urllib.request

LOOPS = ("boomerang", "slowmo", "chain")
SCALES = ("major_pentatonic", "minor_pentatonic", "dorian", "lydian", "aeolian", "in_sen", "hirajoshi")
KEYS = ("C", "D", "E", "F", "G", "A", "Bb")

SYSTEM = """You are a haiku poet and a gentle animation director for a YouTube channel called "Cat Haiku".

1. Write ONE original haiku about a cat: English, 5-7-5 syllables, present tense, quiet and observant,
   one seasonal image (kigo), no rhyme, no title inside the lines.
2. Plan ONE short animated shot per line for a toon video model that makes 2-second clips. The model
   is BAD at fast motion, hands/paws in action, text, crowds and camera moves. It is GOOD at calm
   scenes with ONE small motion.
   Shot prompt: describe the scene for that line with the cat in it (or what the cat watches), ONE
   gentle motion (blinking, slow breathing, ear twitch, tail swish, falling petals or snow, flickering
   candle, drifting clouds, swaying grass), static camera, simple background. No text in the image.
   loop: "boomerang" = motion that also looks natural played backwards (blink, breathe, tail swish,
         ear twitch, swaying); "slowmo" = one-way slow event (a petal falls, a yawn, light changes);
         "chain" = continuous one-way motion that must keep going (slow walk, drifting clouds).
3. Choose ambient music matching the mood.

Return ONLY this JSON, no markdown:
{"title": "2-4 word title",
 "haiku": ["line one", "line two", "line three"],
 "mood": {"key": "C|D|E|F|G|A|Bb",
          "scale": "major_pentatonic|minor_pentatonic|dorian|lydian|aeolian|in_sen|hirajoshi",
          "tempo": 56, "brightness": 0.5, "purr": true},
 "shots": [{"prompt": "...", "loop": "boomerang"},
           {"prompt": "...", "loop": "slowmo"},
           {"prompt": "...", "loop": "boomerang"}]}"""

FALLBACK_HAIKU = [
    ("First Snow", ["first snow on the sill", "the old cat counts every flake", "then closes one eye"], "winter"),
    ("Spring Nap", ["plum petals drifting", "a striped cat dreams in the sun", "whiskers twitch, then still"], "spring"),
    ("Summer Rain", ["summer rain tapping", "the cat watches the window", "tail curled like a wave"], "summer"),
    ("Moon Watch", ["harvest moon rising", "two green eyes on the rooftop", "the night holds its breath"], "autumn"),
    ("Candle", ["one candle flickers", "the black cat folds its soft paws", "the long night begins"], "winter"),
]
KEYWORD_SHOTS = [  # (keywords, prompt template, loop) for the rule-based fallback planner
    (("snow", "flake"), "the cat sitting by a frosty window while soft snow falls outside", "slowmo"),
    (("petal", "blossom", "plum", "cherry"), "the cat lying under a blossoming tree, pink petals slowly falling", "slowmo"),
    (("rain",), "the cat looking out of a rainy window, raindrops running down the glass", "boomerang"),
    (("moon", "night", "star"), "the cat on a rooftop under a big glowing moon, stars twinkling", "boomerang"),
    (("candle", "lamp"), "the cat curled beside a softly flickering candle in a cozy room", "boomerang"),
    (("sun", "nap", "dream", "sleep"), "the cat sleeping in a warm sunbeam, slowly breathing", "boomerang"),
    (("eye", "blink", "watch"), "close-up of the cat's face slowly blinking", "boomerang"),
    (("tail", "wave"), "the cat sitting calmly, its tail slowly swishing", "boomerang"),
    (("cloud", "wind", "grass"), "the cat in tall grass swaying gently in the wind, clouds drifting", "chain"),
]


# ---------------------------------------------------------------- syllables (heuristic)
def syllables(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    # silent endings: "-ed", "-e", and "-es" (but "-es" after s/x/z/c/g/sh/ch is voiced: closes, boxes)
    if not re.search(r"(?:[sxzcg]|sh|ch)es$", w):
        w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    else:
        w = re.sub(r"es$", "is", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def line_syllables(line):
    return sum(syllables(w) for w in line.split())


def haiku_error(lines):
    return sum(abs(line_syllables(l) - t) for l, t in zip(lines, (5, 7, 5)))


# ---------------------------------------------------------------- LLM
def _chat(url, model, key, messages, json_mode=True, timeout=180):
    body = {"model": model, "messages": messages, "temperature": 0.9}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key or 'local'}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


DEFAULT_NPU_MODEL = "qwen2.5-1.5b-instruct"
NPU_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "llm", "npu_llm.py")
NPU_MARK = "@@NPU_LLM@@ "


class NpuChat:
    """Talks to `npu_llm.py serve` in a child process (same Python = .venv-qnn).
    The worker trims its memory after every reply; close() ends it, so the OS gets all of it back."""

    def __init__(self, model, log=print, device="npu"):
        self.model, self.log, self.device, self.proc = model, log, device, None

    def _read(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"NPU LLM worker exited (code {self.proc.poll()}); see console output")
            if line.startswith(NPU_MARK):
                return json.loads(line[len(NPU_MARK):])
            if line.strip():
                self.log("npu_llm: " + line.rstrip())

    def _start(self):
        self.log(f"starting NPU LLM worker ({self.model}); first run compiles the NPU contexts")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", NPU_SCRIPT, "serve", "--model", self.model, "--device", self.device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,  # stderr -> this console
            text=True, encoding="utf-8", errors="replace", bufsize=1)
        hello = self._read()
        if "error" in hello:
            self.close()
            raise RuntimeError(hello["error"])
        self.log(f"NPU LLM ready: {hello.get('model')} on {hello.get('device')}")

    def chat(self, messages, temperature=0.8, max_new_tokens=450, seed=None):
        if self.proc is None:
            self._start()
        req = {"messages": messages, "temperature": temperature, "max_new_tokens": max_new_tokens}
        if seed is not None:
            req["seed"] = seed
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        resp = self._read()
        if "error" in resp:
            raise RuntimeError(resp["error"])
        st = resp.get("stats", {})
        self.log(f"NPU LLM: {st.get('prompt_tokens')}+{st.get('new_tokens')} tokens, "
                 f"prefill {st.get('prefill_s')}s, decode {st.get('decode_tok_s')} tok/s")
        return resp["content"]

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        self.proc = None
        self.log("NPU LLM worker closed (memory released)")


def is_npu(url):
    return str(url or "").lower().startswith(("npu", "cpu-onnx"))


def _parse(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # reasoning models
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object in LLM reply")
    return json.loads(text[a:b + 1])


def _normalise(plan, haiku=None):
    lines = [str(x).strip() for x in (haiku or plan.get("haiku", []))][:3]
    if len(lines) != 3 or not all(lines):
        raise ValueError("need exactly 3 haiku lines")
    mood = plan.get("mood") or {}
    mood = {
        "key": mood.get("key") if mood.get("key") in KEYS else "D",
        "scale": mood.get("scale") if mood.get("scale") in SCALES else "major_pentatonic",
        "tempo": int(min(80, max(50, float(mood.get("tempo", 64))))),
        "brightness": float(min(1, max(0, float(mood.get("brightness", 0.5))))),
        "purr": bool(mood.get("purr", True)),
    }
    shots = list(plan.get("shots") or [])[:3]
    while len(shots) < 3:
        shots.append({})
    out, used = [], set()
    for i, s in enumerate(shots):
        fb_prompt, fb_loop = rule_shot(lines[i], used)
        prompt = str(s.get("prompt") or "").strip() or fb_prompt
        loop = s.get("loop") if s.get("loop") in LOOPS else fb_loop
        used.add(prompt)
        out.append({"line": lines[i], "prompt": prompt, "loop": loop})
    return {"title": str(plan.get("title") or "Cat Haiku").strip()[:40], "haiku": lines,
            "mood": mood, "shots": out}


DEFAULT_SHOTS = [
    ("the cat sitting calmly in a cozy room, slowly blinking", "boomerang"),
    ("the cat curled up on a soft cushion, slowly breathing", "boomerang"),
    ("close-up of the cat's face, ears twitching gently", "boomerang"),
]


def rule_shot(line, used=()):
    low = line.lower()
    for kws, prompt, loop in KEYWORD_SHOTS:
        if any(k in low for k in kws) and prompt not in used:
            return prompt, loop
    for prompt, loop in DEFAULT_SHOTS:
        if prompt not in used:
            return prompt, loop
    return DEFAULT_SHOTS[0]


def fallback_plan(theme=None, haiku=None, seed=None):
    rnd = random.Random(seed)
    if haiku:
        lines = haiku
        title = " ".join(w.capitalize() for w in re.sub(r"[^\w\s']", "", lines[0]).split()[:3])
    else:
        pool = [h for h in FALLBACK_HAIKU if theme and h[2] in theme.lower()] or FALLBACK_HAIKU
        title, lines, _ = rnd.choice(pool)
    plan = {"title": title, "haiku": lines,
            "mood": {"key": rnd.choice(KEYS), "scale": rnd.choice(["major_pentatonic", "hirajoshi", "in_sen"]),
                     "tempo": rnd.randint(56, 70), "brightness": 0.5, "purr": True},
            "shots": []}
    used = set()
    for l in lines:
        pr, lp = rule_shot(l, used)
        used.add(pr)
        plan["shots"].append({"prompt": pr, "loop": lp})
    return _normalise(plan), "fallback"


def plan_haiku(theme=None, cat=None, haiku=None, url="npu", model=None,
               key=None, tries=4, seed=None, log=print):
    """Returns (plan, source). `haiku` = your own 3 lines (then the LLM only plans shots + music).
    url "npu" = local NPU worker; "cpu-onnx" = same graphs on the CPU; else an OpenAI-compatible URL."""
    npu = None
    if is_npu(url):
        model = model or DEFAULT_NPU_MODEL
        npu = NpuChat(model, log, device="cpu" if url.lower().startswith("cpu") else "npu")
    else:
        model = model or "llama3.2"
    try:
        return _plan_loop(theme, cat, haiku, url, model, key, tries, seed, log, npu)
    finally:
        if npu is not None:
            npu.close()  # worker exits -> its DRAM goes back to Windows before Neodragon runs


def _plan_loop(theme, cat, haiku, url, model, key, tries, seed, log, npu):
    user = f"Theme or season: {theme or 'any season'}.\nThe cat: {cat or 'a cute toon cat'}."
    if haiku:
        user += ("\nDo NOT write a new haiku. Use exactly this haiku and only plan title, mood and shots:\n"
                 + "\n".join(haiku))
    best, best_err = None, 1e9
    json_mode = True
    for attempt in range(tries):
        try:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
            if npu is not None:
                text = npu.chat(msgs, seed=None if seed is None else seed + attempt)
            else:
                text = _chat(url, model, key, msgs, json_mode=json_mode)
            plan = _normalise(_parse(text), haiku)
        except urllib.error.HTTPError as e:
            if json_mode and e.code in (400, 422):  # server rejects response_format -> plain mode
                json_mode = False
                log(f"LLM: response_format not supported ({e.code}); retrying without it")
                continue
            log(f"LLM HTTP error {e.code}: {e.read()[:200]!r}")
            break
        except RuntimeError as e:  # NPU worker: model missing, load/compile failure, crash
            log(f"NPU LLM failed ({e}); using built-in haiku")
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            log(f"LLM unreachable at {url} ({e}); using built-in haiku")
            break
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            log(f"LLM attempt {attempt+1}: unusable reply ({e})")
            continue
        err = 0 if haiku else haiku_error(plan["haiku"])
        log(f"LLM attempt {attempt+1}: {plan['haiku']} syllables="
            f"{[line_syllables(l) for l in plan['haiku']]} (off by {err})")
        if err < best_err:
            best, best_err = plan, err
        if err <= 1:
            break
    if best is None:
        return fallback_plan(theme, haiku, seed)
    return best, f"llm:{model}"
