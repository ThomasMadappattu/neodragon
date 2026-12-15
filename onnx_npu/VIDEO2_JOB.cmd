@echo off
rem Double-click: chunked stage-2 NPU compile/check + two Neodragon clips (DiT on NPU, rest fp32 CPU).
rem Videos: onnx_npu\videos   Logs: onnx_npu\logs\g*.log
title Neodragon video2 job
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0video2_job.ps1"
echo.
echo Finished. Videos are in %~dp0videos
pause
