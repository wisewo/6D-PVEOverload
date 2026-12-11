@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "v2python=%~dp0.venv-controller\Scripts\python.exe"
if exist "%v2python%" goto dependencies
if exist "%~dp0.venv\Scripts\python.exe" set "v2python=%~dp0.venv\Scripts\python.exe"
if exist "%v2python%" goto dependencies
if exist "%~dp0..\.venv\Scripts\python.exe" set "v2python=%~dp0..\.venv\Scripts\python.exe"
if exist "%v2python%" goto dependencies
py -3 -m venv "%~dp0.venv-controller" || exit /b 1
:dependencies
"%v2python%" -c "import clearml, filelock, numpy, yaml" >nul 2>&1
if errorlevel 1 (
  "%v2python%" -m pip install "clearml>=2.3,<3" "filelock>=3.13,<4" "numpy>=1.26,<3" "PyYAML>=6,<7" || exit /b 1
)
"%v2python%" -u "%~dp0orchestrator.py"
exit /b %errorlevel%
