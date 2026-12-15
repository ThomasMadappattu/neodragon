@echo off
rem Double-click: fox + cartoon-robot clips (DiT stages 0+1 on NPU, stage 2 on CPU, frame-by-frame VAE).
rem Videos: onnx_npu\videos   Logs: onnx_npu\logs\k*.log
title Neodragon video4 job
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0video4_job.ps1"
echo.
echo Finished. Videos are in %~dp0videos
pause
