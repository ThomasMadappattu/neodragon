@echo off
rem Double-click: queued Neodragon video generation (waits for the overnight benchmark's CPU step).
rem Videos: onnx_npu\videos   Logs: onnx_npu\logs\v*.log
title Neodragon video job
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0video_job.ps1"
echo.
echo Finished. Videos are in %~dp0videos
pause
