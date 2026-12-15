@echo off
rem ==========================================================================================
rem  One-time setup for shotkit diagrams: mermaid-cli (mmdc). Uses Microsoft Edge to draw, so the
rem  ~150 MB Chrome download is skipped. Needs Node.js (ARM64):  winget install OpenJS.NodeJS.LTS
rem ==========================================================================================
title shotkit: install mermaid-cli
where node >nul 2>&1 || (echo Node.js not found. Install it first:  winget install OpenJS.NodeJS.LTS & pause & exit /b 1)
set PUPPETEER_SKIP_DOWNLOAD=1
call npm install -g @mermaid-js/mermaid-cli
echo.
echo Test render:
cd /d "%~dp0.."
".venv-qnn\Scripts\python.exe" -c "import sys; sys.path.insert(0, r'onnx_npu\shotkit'); from styles import get_style; from renderers.mermaid import mmdc_png; print(mmdc_png('flowchart LR\n a --> b', get_style('explainer'), 2, r'onnx_npu\shotkit\cache\mermaid'))"
pause
