@echo off
rem ============================================================================================
rem  Neodragon clip from YOUR first-frame image (DiT stages 0+1 on the NPU, stage 2 on the CPU).
rem
rem  Easiest:  drag a PNG/JPG onto this file  -> uses DEFAULT_PROMPT below
rem  Or run:   FIRST_FRAME_VIDEO.cmd "C:\path\cat.png" "a cartoon cat slowly blinking" [pad]
rem
rem  Tips: the prompt should describe what is IN the image + the motion you want; keep motion
rem  gentle (blinking, breathing, tail swish, slow head turn). 16:10 images work best; others are
rem  center-cropped (or add "pad" as the 3rd argument to keep the whole image).
rem  Output: onnx_npu\videos\<image name>_npu.mp4      Log: onnx_npu\logs\ff_<image name>.log
rem ============================================================================================
setlocal
set "DEFAULT_PROMPT=A cute cartoon cat slowly blinking and gently swishing its tail, 3D animated movie style"

if "%~1"=="" (
    echo Drag a PNG or JPG onto FIRST_FRAME_VIDEO.cmd, or run it with an image path.
    pause
    exit /b 1
)
set "IMG=%~f1"
set "NAME=%~n1"
set "PROMPT=%~2"
if "%PROMPT%"=="" set "PROMPT=%DEFAULT_PROMPT%"
set "FIT=%~3"
if "%FIT%"=="" set "FIT=crop"

cd /d "%~dp0.."
title Neodragon from your image: %NAME%
echo Image : %IMG%
echo Prompt: %PROMPT%
echo Fit   : %FIT%
echo Rendering (about 6-8 minutes)...
".venv-qnn\Scripts\python.exe" onnx_npu\gen_video.py --dit npu --name "%NAME%" --first_frame "%IMG%" --fit %FIT% --prompt "%PROMPT%" > "onnx_npu\logs\ff_%NAME%.log" 2>&1
findstr /c:"[time]" /c:"saved" /c:"WARNING" /c:"Error" "onnx_npu\logs\ff_%NAME%.log"
echo.
echo Video: %~dp0videos\%NAME%_npu.mp4
pause
