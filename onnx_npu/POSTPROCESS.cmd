@echo off
rem Double-click: clean up the clips (2x upscale, Real-ESRGAN anime, fast mode + 48 fps interpolation).
rem Toon boy first, then the fox. Progress: onnx_npu\logs\p1_postprocess.log (one line per frame).
rem For best detail (about 4x slower) add --quality after postprocess.py below.
title Neodragon clip clean-up (fast)
cd /d "%~dp0.."
".venv-qnn\Scripts\python.exe" onnx_npu\postprocess.py onnx_npu\videos\toon_boy_npu.mp4 onnx_npu\videos\fox_npu.mp4 > onnx_npu\logs\p1_postprocess.log 2>&1
type onnx_npu\logs\p1_postprocess.log
echo.
echo Finished. Outputs: %~dp0videos\*_up.mp4 and *_up48.mp4
pause
