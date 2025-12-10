@echo off
echo ===================================
echo Building Energy AI Controller
echo ===================================
echo.
echo Starting Streamlit application...
echo The app will open in your browser automatically.
echo.
echo Press Ctrl+C to stop the server.
echo.
cd /d "%~dp0"
python -m streamlit run app.py
pause
