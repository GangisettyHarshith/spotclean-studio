@echo off
setlocal
title SpotClean Studio - Offline Logo Remover
cd /d "%~dp0"

set "PY="
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)

if not defined PY (
  echo [ERROR] Python 3 was not found on this PC.
  echo Please install Python 3 from https://www.python.org/downloads/ and check "Add Python to PATH".
  pause
  exit /b 1
)

echo Starting SpotClean Studio (100%% offline) on http://127.0.0.1:8765 ...
echo Using: %PY%
"%PY%" server.py
if errorlevel 1 (
  echo.
  echo If packages are missing, run: "%PY%" -m pip install opencv-python numpy pillow
  pause
)
