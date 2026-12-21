@echo off
setlocal enabledelayedexpansion
title VegeRec Launcher
cd /d "%~dp0"

set "APP=.screenshots\vegetable_recognition"
set "PY=C:\ProgramData\anaconda3\python.exe"

if not exist "%APP%\web\app.py" (
    echo [ERROR] Folder not found: %APP%
    echo Place this bat next to ".screenshots" folder.
    pause
    exit /b 1
)

if not exist "%PY%" (
    echo [ERROR] Python not found: %PY%
    echo Please install Anaconda or update PY path in this bat.
    pause
    exit /b 1
)

:MENU
cls
echo =========================================================
echo   VegeRec - Vegetable Recognition Launcher
echo   ResNet18 224x224 / Fused mode / 8 classes / 91.3%% Top1
echo =========================================================
echo.
echo   [1] Flask Web      http://localhost:5000
echo       Login: admin / 123456   user / 123456
echo.
echo   [2] Tkinter GUI    (with camera)
echo   [3] PyQt5 GUI
echo   [4] Stop all
echo   [5] Health check (env + models + port)
echo   [0] Exit
echo.
set /p "C=Your choice: "

if "%C%"=="1" goto WEB
if "%C%"=="2" goto GUI1
if "%C%"=="3" goto GUI2
if "%C%"=="4" goto STOP
if "%C%"=="5" goto CHECK
if "%C%"=="0" goto END
echo Invalid option.
timeout /t 1 /nobreak >nul
goto MENU

:WEB
echo.
echo [1/3] Kill old Python...
taskkill /F /IM python.exe 2>nul
timeout /t 1 /nobreak >nul

echo [2/3] Start Flask...
start "VegeWeb" /MIN "%APP%\run_web.bat"

echo [3/3] Open browser in 3s...
timeout /t 3 /nobreak >nul
start "" http://localhost:5000
echo.
echo DONE - Keep the "VegeWeb" console window open!
pause
goto MENU

:GUI1
echo.
echo Starting Tkinter...
start "VegeTk" "%APP%\run_tk.bat"
pause
goto MENU

:GUI2
echo.
echo Starting PyQt5...
start "VegeQt" "%APP%\run_qt.bat"
pause
goto MENU

:STOP
echo.
echo Killing all python.exe...
taskkill /F /IM python.exe 2>nul
timeout /t 1 /nobreak >nul
echo Done.
pause
goto MENU

:CHECK
echo.
echo ============ Health Check ============
echo.
echo [Python]
"%PY%" --version
echo.
echo [PyTorch]
"%PY%" -c "import torch; print('  torch='+torch.__version__+'  cuda='+str(torch.cuda.is_available()))"
echo.
echo [Flask]
"%PY%" -c "import flask; print('  flask=OK')"
echo.
echo [Models]
set "MDIR=%APP%\models"
set "OK=0"
for %%f in (
    "%MDIR%\transfer_resnet_model.pth"
    "%MDIR%\transfer_alexnet_model.pth"
    "%MDIR%\vegetable_classification_model.pth"
    "%MDIR%\distilled_vegetable_model.pth"
) do (
    if exist %%f (
        echo   [OK]  %%~nxf
        set /a OK+=1
    ) else (
        echo   [MISS] %%~nxf
    )
)
echo   Models found: !OK! / 4
echo.
echo [Port 5000]
netstat -ano 2>nul | findstr ":5000.*LISTENING" >nul
if errorlevel 1 (
    echo   Status: NOT LISTENING
) else (
    echo   Status: LISTENING
)
echo.
echo ======================================
pause
goto MENU

:END
exit /b 0
