@echo off
rem Double-click to run the whole Neodragon ONNX / NPU experiment (setup, export, CPU bench, NPU bench).
rem Logs: onnx_npu\logs\*.log
title Neodragon ONNX NPU experiment
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_onnx_npu.ps1" -Step all
echo.
echo Finished. Logs are in %~dp0logs
pause
