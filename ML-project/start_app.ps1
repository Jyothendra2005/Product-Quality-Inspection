Write-Host "========================================" -ForegroundColor Blue
Write-Host "   Quality Detection AI - Web App" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Blue
Write-Host ""
Write-Host "Starting the web application..." -ForegroundColor Yellow
Write-Host "Open your browser and go to: " -NoNewline
Write-Host "http://localhost:8501" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop the application" -ForegroundColor Red
Write-Host "========================================" -ForegroundColor Blue
Write-Host ""

# Start Streamlit
streamlit run app.py
