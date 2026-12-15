@echo off
rem Frees ~25 GB of benchmark-only files in onnx_npu\dit_onnx (all regenerable).
rem KEEPS: fp32 weights (*.onnx.data of the fp graphs), stage-0/1 fp16 NPU contexts, all fp graphs.
title Neodragon cleanup of benchmark-only files
cd /d "%~dp0dit_onnx"
echo Deleting int8 graphs, weights and NPU contexts (q8c / q8t)...
del /q block_??_q8c* block_??_q8t* 2>nul
echo Deleting failed Adreno GPU contexts...
del /q *_qnngpu_ctx* 2>nul
echo Deleting stage-2 fp16 NPU contexts (they give wrong output)...
del /q block_??_s2_qnn_ctx* 2>nul
echo Deleting partial chunked stage-2 contexts...
del /q block_??_c_s2_qnn_ctx* 2>nul
echo.
echo Done. Free space on C: now:
powershell -NoProfile -Command "'{0:N1} GB free' -f ((Get-PSDrive C).Free/1GB)"
pause
