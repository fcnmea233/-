@echo off
chcp 65001 >nul
title 蔬菜图像分类系统 - Web 服务
cd /d "%~dp0"

:loop
echo.
echo [%date% %time%] 正在启动 Web 服务...
".venv\Scripts\python.exe" web\app.py %*
echo [%date% %time%] 服务已退出（退出码 %ERRORLEVEL%），5 秒后自动重启...
echo 关闭此窗口即可停止服务。
timeout /t 5 /nobreak >nul
goto loop
