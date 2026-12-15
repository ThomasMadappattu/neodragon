@echo off
rem Double-click: free disk space (regenerable files only), then render a 2-second Neodragon clip
rem with DiT stages 0+1 on the NPU and stage 2 on the CPU.  Video: onnx_npu\videos\fox_npu.mp4
title Neodragon 2-second clip (CPU + NPU)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0make_2s_video.ps1"
echo.
echo Finished. Video: %~dp0videos\fox_npu.mp4
pause
