@echo off
rem ==========================================================================================
rem  Cat Haiku: one 15-second toon cat video for one haiku (local LLM + Neodragon + ffmpeg).
rem
rem  Double-click            : random theme, landscape, haiku LLM on the NPU (EXPORT_LLM.cmd + NPU_LLM.cmd once)
rem  From a terminal, e.g.   : onnx_npu\CAT_HAIKU.cmd --theme "first snow" --layout shorts
rem                            onnx_npu\CAT_HAIKU.cmd --cat_image C:\cats\miso.png --theme autumn
rem                            onnx_npu\CAT_HAIKU.cmd --haiku "line one / line two / line three"
rem                            onnx_npu\CAT_HAIKU.cmd --dry_run        (plan + music only, seconds)
rem                            onnx_npu\CAT_HAIKU.cmd --placeholder    (test stitching, no Neodragon)
rem  Ollama instead? set CAT_HAIKU_LLM_URL=http://localhost:11434/v1
rem                  set CAT_HAIKU_LLM_MODEL=qwen2.5:7b   (NPU: folder name, e.g. qwen3-1.7b)
rem  Output: onnx_npu\cat_haiku\episodes\<date>_<title>\<title>_<layout>.mp4
rem ==========================================================================================
title Cat Haiku generator
cd /d "%~dp0.."
".venv-qnn\Scripts\python.exe" onnx_npu\cat_haiku\cat_haiku.py %*
echo.
pause
