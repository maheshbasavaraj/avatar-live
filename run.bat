@echo off
cd /d "%~dp0"
set OLLAMA_MODEL=gemma4:e2b
set KOKORO_VOICE=af_heart
set PORT=8770
start "" http://127.0.0.1:8770
".venv\Scripts\python.exe" app\server.py
pause
