@echo off
setlocal EnableExtensions
title Padwork
cd /d "%~dp0"
if not exist "padwork\app.py" goto unzip
set "BASE=%LOCALAPPDATA%\Padwork"
set "PYENV=%BASE%\python-env"
set "READY=%PYENV%\ready-1.txt"
set "UV=%BASE%\uv\uv.exe"
set "PYTHONHOME="
set "PYTHONPATH="
if exist "%READY%" goto start

echo.
echo   Setting up Padwork. This happens once and needs the internet.
echo.
echo   It fetches Python and the parts Padwork runs on: about 350 MB,
echo   or about 3 GB if this PC has an NVIDIA graphics card.
echo   Everything goes into %BASE%
echo.
if not exist "%BASE%\uv" mkdir "%BASE%\uv"
set "UV_PYTHON_INSTALL_DIR=%BASE%\python"
set "UV_CACHE_DIR=%BASE%\cache"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_NO_CONFIG=1"
set "UV_HTTP_TIMEOUT=120"
if exist "%UV%" goto python

curl.exe -L --fail --retry 3 -o "%BASE%\uv.zip" "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip"
if errorlevel 1 goto network
certutil -hashfile "%BASE%\uv.zip" SHA256 | findstr /i "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f" >nul
if errorlevel 1 goto damaged
tar.exe -xf "%BASE%\uv.zip" -C "%BASE%\uv"
if errorlevel 1 goto damaged
del "%BASE%\uv.zip"

:python
"%UV%" venv --python 3.12 --allow-existing "%PYENV%"
if errorlevel 1 goto network
"%UV%" pip install --python "%PYENV%\Scripts\python.exe" -r requirements.txt --torch-backend=auto
if not errorlevel 1 goto check
echo.
echo   That did not work. Trying the standard version instead.
echo.
"%UV%" pip install --python "%PYENV%\Scripts\python.exe" -r requirements.txt
if errorlevel 1 goto network

:check
"%PYENV%\Scripts\python.exe" -c "import padwork.engine as e; e.lib(); import scipy.signal, soundfile, av, onnxruntime, torch, PySide6.QtWidgets"
if errorlevel 1 goto broken
echo ready > "%READY%"
rmdir /s /q "%BASE%\cache" 2>nul
echo.
echo   Done. Padwork is opening.

:start
start "" "%PYENV%\Scripts\pythonw.exe" -m padwork %*
exit /b 0

:unzip
echo.
echo   Unzip the whole Padwork folder first, then start it from there.
echo.
pause
exit /b 1

:network
echo.
echo   A download did not finish. Check the internet connection and start this again.
echo   It carries on with what is already there.
echo.
pause
exit /b 1

:damaged
del "%BASE%\uv.zip" 2>nul
echo.
echo   A download arrived damaged. Start this again to fetch a fresh copy.
echo.
pause
exit /b 1

:broken
echo.
echo   The parts are there but do not start. The lines above say why.
echo   If they mention VCRUNTIME or MSVCP, install Microsoft's Visual C++ Redistributable (x64):
echo   https://aka.ms/vs/17/release/vc_redist.x64.exe
echo   and start this again.
echo.
pause
exit /b 1
