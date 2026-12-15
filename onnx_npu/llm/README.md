# Haiku LLM on the Snapdragon NPU

Hugging Face chat model → static-shape ONNX (KV cache as graph I/O) → onnxruntime-qnn, HTP fp16.
No torch at runtime, no Ollama.

| file | venv | what |
|---|---|---|
| `llm_core.py` | `.venv` (x64) | Llama-family decoder rewritten for fixed shapes, ≤4-D tensors, fp16-safe RMSNorm |
| `export_llm_onnx.py` | `.venv` (x64) | downloads the HF model, checks greedy output == HF, writes graphs to `models/<name>/` |
| `npu_llm.py` | `.venv-qnn` (ARM64) | `compile`, `chat`, `check` (NPU vs CPU), `serve` (worker for Cat Haiku) |

```powershell
onnx_npu\EXPORT_LLM.cmd                                   # default Qwen/Qwen2.5-1.5B-Instruct
onnx_npu\EXPORT_LLM.cmd --model Qwen/Qwen3-1.7B           # alternatives (any Llama/Qwen2/Qwen3/Mistral layout)
onnx_npu\NPU_LLM.cmd                                      # compile + check + test   (log: logs\npu_llm.log)
.venv-qnn\Scripts\python.exe onnx_npu\llm\npu_llm.py chat "a haiku about a cat" --model qwen3-1.7b
.venv-qnn\Scripts\python.exe onnx_npu\llm\npu_llm.py compile --prune   # delete fp32 graphs, keep NPU contexts
```

How a token is computed: embedding row from `embed.npy` (memory-mapped) → `chunk_00..` (4 decoder layers
each, one QNN context each) → `head` (norm + lm_head) → numpy sampling. Each chunk gets the cache
`[1, kv_heads, C, head_dim]` per layer and returns only the new token's K/V, which the host writes at
slot `pos`. The prompt is fed one token at a time through the same graph (no separate prefill graph =
one set of weights on the NPU). Context `C` defaults to 1280 (`--ctx` at export).

Memory: `chat()` zeroes the cache and calls `EmptyWorkingSet` after each reply; the Cat Haiku worker
quits as soon as the plan is written, so Windows gets everything back before Neodragon starts.

If `check` says NPU output differs (non-finite logits, different argmax), fp16 overflowed inside
the model on the HTP. Qwen2.5 has large activation outliers, and RMSNorm is pre-scaled to handle them,
but the MLP can still overflow. Then export `HuggingFaceTB/SmolLM2-1.7B-Instruct` or
`meta-llama/Llama-3.2-1B-Instruct` (gated: `huggingface-cli login` first), or use `--llm_url cpu-onnx`.
