@echo off
setlocal
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate.bat
echo Installing dependencies...
pip install -r requirements.txt
set PYTHONPATH=%cd%
echo Starting QChat at http://localhost:8000 ...
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
