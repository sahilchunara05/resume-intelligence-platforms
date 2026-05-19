@echo off
if not exist ".venv" (
    echo Creating venv...
    python -m venv .venv
)
call .venv\Scripts\activate.bat
echo Installing dependencies...
pip install streamlit pandas typing_extensions
pip install -e ml-service\ml-engine
echo Starting Streamlit...
streamlit run app.py
