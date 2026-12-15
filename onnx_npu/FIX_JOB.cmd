@echo off
rem Double-click: stage-2 NPU fix + video generation (+ clean re-measure after the night run).
rem Videos: onnx_npu\videos   Logs: onnx_npu\logs\f*.log   Summary: onnx_npu\logs\SUMMARY.md
title Neodragon fix + video job
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0fix_job.ps1"
echo.
echo Finished. Videos are in %~dp0videos
pause
