@echo off
rem Double-click: 2-second toon clip (DiT stages 0+1 on NPU, stage 2 on CPU). Video: onnx_npu\videos\toon_boy_npu.mp4
title Neodragon toon boy (CPU + NPU)
cd /d "%~dp0.."
".venv-qnn\Scripts\python.exe" onnx_npu\gen_video.py --dit npu --name toon_boy --prompt "A cheerful cartoon boy waving both hands hello, 3D animated movie style, big expressive eyes, bright colors, simple sunny park background" > onnx_npu\logs\t1_toon_boy.log 2>&1
type onnx_npu\logs\t1_toon_boy.log | findstr /c:"[time]" /c:"saved" /c:"WARNING" /c:"Error"
echo.
echo Finished. Video: %~dp0videos\toon_boy_npu.mp4
pause
