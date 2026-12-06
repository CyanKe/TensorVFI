@echo off
rem TensorRIFE - launch the GUI without a console window.
rem Keep this file ASCII-only: cmd.exe reads it in the OEM codepage.
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=D:\RIFE-env\Scripts\pythonw.exe"
if not exist "%PY%" (
  echo [TensorRIFE] Python environment not found: .venv or D:\RIFE-env
  pause
  exit /b 1
)
start "" "%PY%" "%ROOT%tensorrife\main.py" %*
endlocal
