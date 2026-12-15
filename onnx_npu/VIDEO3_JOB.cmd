@echo off
rem Double-click: Neodragon clips with DiT stages 0+1 on the NPU and stage 2 on the CPU.
rem Videos: onnx_npu\videos   Logs: onnx_npu\logs\h*.log
title Neodragon video3 job (NPU + CPU stage 2)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0video3_job.ps1"
echo.
echo Finished. Videos are in %~dp0videos
pause
