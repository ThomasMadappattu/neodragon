@echo off
rem Double-click: safety net - after the night run + fix job, re-render missing NPU videos and rewrite the summary.
title Neodragon final job
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0final_job.ps1"
echo.
echo Finished. Videos: %~dp0videos   Summary: %~dp0logs\SUMMARY.md
pause
