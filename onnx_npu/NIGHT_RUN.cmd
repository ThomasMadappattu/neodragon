@echo off
rem Double-click: overnight Neodragon DiT benchmark (NPU fp16, CPU, NPU int8 x2, GPU).
rem Results: onnx_npu\logs\SUMMARY.md   (per-step logs in onnx_npu\logs)
title Neodragon DiT overnight benchmark
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0night_run.ps1"
echo.
echo Finished. See %~dp0logs\SUMMARY.md
pause
