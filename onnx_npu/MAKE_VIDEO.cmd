@echo off
rem ==========================================================================================
rem  shotkit: narrated explainer / cooking videos (Mermaid diagrams, Windows voices, Neodragon b-roll)
rem    Double-click : renders both examples (explainer + cooking Short with fake b-roll) as a test
rem    Terminal     : onnx_npu\MAKE_VIDEO.cmd explainer --outline C:\notes\topic.md
rem                   onnx_npu\MAKE_VIDEO.cmd cooking --recipe my_recipe.json --layout shorts
rem                   onnx_npu\MAKE_VIDEO.cmd cooking --dish "chana masala" --system tadka
rem                   onnx_npu\MAKE_VIDEO.cmd render path\to\plan.json
rem  Output: onnx_npu\shotkit\episodes\<date>_<title>\
rem ==========================================================================================
title shotkit
cd /d "%~dp0.."
set PY=.venv-qnn\Scripts\python.exe
if "%~1"=="" (
  %PY% onnx_npu\shotkit\make_video.py explainer --outline onnx_npu\shotkit\examples\hash_tables.md
  %PY% onnx_npu\shotkit\make_video.py cooking --recipe onnx_npu\shotkit\examples\recipe_tofu_bowl.json --layout shorts --placeholder
) else (
  %PY% onnx_npu\shotkit\make_video.py %*
)
echo.
pause
