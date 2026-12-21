@echo off
title VegeQt
cd /d "%~dp0"
set KMP_DUPLICATE_LIB_OK=TRUE
echo [VegeQt] Starting PyQt5 GUI...
"C:\ProgramData\anaconda3\python.exe" 10.pyqt5_classifier.py
pause
