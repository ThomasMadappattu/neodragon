@echo off
rem ==========================================================================================
rem  Step 1 (once): export a Hugging Face chat LLM to static ONNX graphs for the NPU.
rem  Uses the x64 .venv (torch + transformers), downloads the model from Hugging Face.
rem    Double-click             : Qwen/Qwen2.5-1.5B-Instruct  (~3 GB download, ~6 GB graphs)
rem    From a terminal, e.g.    : onnx_npu\EXPORT_LLM.cmd --model Qwen/Qwen3-1.7B
rem                               onnx_npu\EXPORT_LLM.cmd --model HuggingFaceTB/SmolLM2-1.7B-Instruct
rem                               onnx_npu\EXPORT_LLM.cmd --model Qwen/Qwen2.5-0.5B-Instruct
rem  Then run NPU_LLM.cmd (compiles NPU contexts + smoke test).
rem ==========================================================================================
title Export LLM for NPU
cd /d "%~dp0.."
if not exist logs mkdir logs
".venv\Scripts\python.exe" onnx_npu\llm\export_llm_onnx.py %* 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath logs\export_llm.log"
echo.
pause
