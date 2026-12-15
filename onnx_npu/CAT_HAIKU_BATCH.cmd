@echo off
rem Overnight batch: one Cat Haiku episode per theme below (about 30-60 min each).
rem Edit THEMES / extra options, then double-click. A failed episode doesn't stop the batch;
rem resume it later with:  onnx_npu\CAT_HAIKU.cmd --episode onnx_npu\cat_haiku\episodes\<folder>
title Cat Haiku batch
cd /d "%~dp0.."
set OPTS=--layout shorts
rem set OPTS=--layout shorts --cat_image C:\cats\miso_sitting.png --cat_image C:\cats\miso_window.png
for %%T in ("first snow" "plum blossoms" "summer rain" "harvest moon" "winter candle") do (
    echo.
    echo ===== %%~T =====
    ".venv-qnn\Scripts\python.exe" onnx_npu\cat_haiku\cat_haiku.py --theme "%%~T" %OPTS%
)
echo.
echo Batch finished. Episodes: %~dp0cat_haiku\episodes
pause
