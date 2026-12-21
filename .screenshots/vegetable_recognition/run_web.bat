@echo off
title VegeWeb
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
echo [VegeWeb] Starting Flask on http://localhost:5000
"C:\ProgramData\anaconda3\python.exe" web\app.py
pause
