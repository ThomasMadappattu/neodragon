"""
Small JSON-returning LLM helper shared by planners. Same backends as Cat Haiku:
  "npu" (default, onnx_npu/llm worker), "cpu-onnx", or an OpenAI-compatible URL (Ollama, LM Studio).
Use as a context manager so the NPU worker exits (and frees its RAM) when planning is done:

    with LLM(url, model, log=log) as llm:
        obj = llm.ask_json(SYSTEM, user, check=my_validator)
"""
import os
import sys
import urllib.error

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "cat_haiku"))
import haiku_llm as H  # noqa: E402


class LLM:
    def __init__(self, url="npu", model=None, key=None, log=print):
        self.url, self.key, self.log = url, key, log
        self.npu = None
        if H.is_npu(url):
            self.model = model or H.DEFAULT_NPU_MODEL
            self.npu = H.NpuChat(self.model, log, device="cpu" if url.lower().startswith("cpu") else "npu")
        else:
            self.model = model or "llama3.2"
        self.json_mode = True
        self.dead = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.npu is not None:
            self.npu.close()

    def ask_json(self, system, user, check=None, tries=3, temperature=0.7, max_new_tokens=700):
        """Returns a dict, or None if the LLM is unavailable or never produced valid output.
        check(obj) may raise ValueError to reject an answer (the reason is fed back on retry)."""
        if self.dead:
            return None
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for attempt in range(tries):
            try:
                if self.npu is not None:
                    text = self.npu.chat(msgs, temperature=temperature, max_new_tokens=max_new_tokens)
                else:
                    text = H._chat(self.url, self.model, self.key, msgs, json_mode=self.json_mode)
                obj = H._parse(text)
                if check:
                    check(obj)
                return obj
            except urllib.error.HTTPError as e:
                if self.json_mode and e.code in (400, 422):
                    self.json_mode = False
                    continue
                self.log(f"LLM HTTP error {e.code}")
                break
            except (RuntimeError, urllib.error.URLError, ConnectionError, TimeoutError) as e:
                self.log(f"LLM unavailable ({e})")
                self.dead = True
                break
            except (ValueError, KeyError, TypeError) as e:
                self.log(f"LLM attempt {attempt + 1}: rejected ({e})")
                msgs = msgs[:2] + [{"role": "assistant", "content": "(invalid)"},
                                   {"role": "user", "content": f"That was invalid: {e}. Reply with corrected JSON only."}]
        return None
