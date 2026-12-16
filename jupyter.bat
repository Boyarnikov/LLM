@echo off
rem Open practice.ipynb in Jupyter using the prepared environment (.venv).
rem Double-click this file.
cd /d "%~dp0"
set PYTHONUTF8=1
set HF_HUB_DISABLE_XET=1
".venv\Scripts\python.exe" -m notebook
pause
