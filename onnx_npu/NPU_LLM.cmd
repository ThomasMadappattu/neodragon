@echo off
rem ==========================================================================================
rem  Step 2: compile the exported LLM for the Hexagon NPU (first run only), smoke test,
rem  accuracy check NPU fp16 vs CPU fp32, then one haiku. Log: logs\npu_llm.log
rem  Other model:  set NPU_LLM_MODEL=qwen3-1.7b   (folder name under onnx_npu\llm\models)
rem ==========================================================================================
title NPU LLM compile + test
cd /d "%~dp0.."
if not exist logs mkdir logs
set PY=.venv-qnn\Scripts\python.exe
(
  echo ===== compile %date% %time%
  %PY% onnx_npu\llm\npu_llm.py compile
  echo ===== check NPU vs CPU
  %PY% onnx_npu\llm\npu_llm.py check
  echo ===== chat
  %PY% onnx_npu\llm\npu_llm.py chat "Write one haiku about a cat watching the first snow."
) 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath logs\npu_llm.log"
echo.
pause
