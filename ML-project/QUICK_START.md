## 🚀 Quick Start Guide

### If you're getting "ModuleNotFoundError: No module named 'plotly'" error:

**Step 1: Install Missing Packages**
```bash
pip install plotly pandas
```

**Or run the installer:**
```bash
# Double-click this file:
install_requirements.bat
```

**Step 2: Start the Web App**
```bash
streamlit run app.py
```

**Or use the launcher:**
```bash
# Double-click this file:
start_app.bat
```

### Alternative: Use Simple Version

If you continue having issues with plotly, use the simplified version:
```bash
streamlit run app_simple.py
```

This version uses built-in Streamlit charts instead of plotly.

### Step 3: Open Browser
Go to: **http://localhost:8501**

---

## 🔧 Troubleshooting

### Package Installation Issues:
```bash
# Update pip first
python -m pip install --upgrade pip

# Install packages one by one
pip install streamlit
pip install plotly
pip install pandas
pip install torch torchvision
```

### Environment Issues:
```bash
# Check Python version (should be 3.7+)
python --version

# Check if packages are installed
python -c "import streamlit; print('Streamlit OK')"
python -c "import plotly; print('Plotly OK')"
```

### Port Issues:
```bash
# Try different port if 8501 is busy
streamlit run app.py --server.port 8502
```

---

## ✅ Success Checklist

- [ ] Python 3.7+ installed
- [ ] All packages installed (streamlit, plotly, pandas, torch, torchvision)
- [ ] Model trained (best_model.pth exists)
- [ ] Web app starts without errors
- [ ] Browser opens to http://localhost:8501

---

**🎉 Once everything is working, you'll have a beautiful web interface for your AI quality detection system!**
