@echo off
echo ========================================
echo   Installing Quality Detection AI
echo ========================================
echo.
echo Installing required packages...
echo.

pip install torch torchvision
pip install streamlit plotly pandas
pip install scikit-learn pillow tqdm

echo.
echo ========================================
echo   Installation Complete!
echo ========================================
echo.
echo To start the web application, run:
echo   streamlit run app.py
echo.
echo Or double-click: start_app.bat
echo ========================================
pause
