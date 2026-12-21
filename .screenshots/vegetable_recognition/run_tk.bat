@echo off
title VegeTk
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
echo [VegeTk] Starting Tkinter GUI...
"C:\ProgramData\anaconda3\python.exe" 5.classifier_camera_ui.py
pause
