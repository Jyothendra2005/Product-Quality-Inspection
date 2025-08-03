# Quality Detection AI - Web Application

🔍 **AI-Powered Quality Control System**

A complete web-based solution for automated quality inspection using deep learning.

## 🚀 Quick Start

### 1. Start the Web Application

**Option A - Double-click launcher:**
```
start_app.bat  (Windows Command Prompt)
start_app.ps1  (PowerShell)
```

**Option B - Command line:**
```bash
streamlit run app.py
```

### 2. Open Your Browser
Go to: **http://localhost:8501**

## 📱 Features

### 🖼️ Single Image Analysis
- Upload any image (PNG, JPG, JPEG)
- Get instant quality predictions
- View confidence scores and detailed analysis
- Interactive charts and visualizations

### 📦 Batch Processing
- Process multiple images at once
- Upload ZIP files with images
- Download results as CSV
- Summary statistics and charts

### 🤖 Model Information
- Detailed model architecture
- Training configuration
- Performance metrics
- Usage instructions

## 🎯 How to Use

### Single Image Analysis:
1. Go to the main page
2. Upload an image using the file uploader
3. Wait for AI analysis (usually < 1 second)
4. Review prediction and confidence scores

### Batch Processing:
1. Click "📦 Batch Processing" in the sidebar
2. Choose "Multiple Images" or "ZIP File"
3. Upload your images
4. Click "🚀 Start Batch Processing"
5. Download results as CSV

## 📊 Understanding Results

### Predictions:
- **✅ GOOD**: Item meets quality standards
- **❌ DEFECT**: Item has quality issues

### Confidence Levels:
- **🟢 Very High (>90%)**: Highly reliable prediction
- **🟡 High (70-90%)**: Reliable prediction
- **🟠 Low (<70%)**: Consider manual inspection

### Recommendations:
- **High confidence defects**: Reject or inspect further
- **High confidence good**: Approve for use
- **Low confidence**: Manual inspection recommended

## 🔧 Technical Details

### Model Architecture:
- **Base**: EfficientNet-B0 (pre-trained on ImageNet)
- **Classes**: Good, Defect
- **Input Size**: 224×224 pixels
- **Framework**: PyTorch

### Performance Optimizations:
- Model caching for faster loading
- Efficient batch processing
- Progressive image loading
- Responsive design

## 📁 Project Structure

```
ML-project/
├── app.py                     # Main Streamlit app
├── pages/
│   ├── 1_📦_Batch_Processing.py   # Batch processing page
│   └── 2_🤖_Model_Info.py         # Model information page
├── model_utils.py             # Model utilities
├── trainer.py                 # Basic training script
├── trainer_improved.py        # Advanced training script
├── data_augmentation.py       # Data augmentation tools
├── infer.py                   # Command-line inference
├── best_model.pth            # Trained model weights
├── requirements.txt          # Python dependencies
├── start_app.bat            # Windows launcher
├── start_app.ps1            # PowerShell launcher
└── data/                    # Training data
    ├── train/
    │   ├── good/
    │   └── defect/
    └── val/
        ├── good/
        └── defect/
```

## 🛠️ Customization

### Adding New Features:
1. Create new pages in the `pages/` folder
2. Follow Streamlit naming convention: `N_🔀_Page_Name.py`
3. Import and modify model utilities as needed

### Styling:
- Modify CSS in `app.py` for custom styling
- Use Streamlit's built-in components
- Add custom charts with Plotly

### Model Updates:
- Retrain model: `python trainer_improved.py`
- Replace `best_model.pth` with new weights
- Restart the web application

## 🔍 Troubleshooting

### Web App Won't Start:
```bash
# Check if Streamlit is installed
pip install streamlit

# Check if port is available
netstat -an | findstr :8501

# Try different port
streamlit run app.py --server.port 8502
```

### Model Loading Error:
```bash
# Train the model first
python trainer.py

# Check if best_model.pth exists
dir best_model.pth
```

### Performance Issues:
- Use smaller batch sizes for processing
- Close other applications to free memory
- Consider using CPU mode for large batches

## 📞 Support

For issues or questions:
1. Check the **🤖 Model Info** page for troubleshooting
2. Review model training logs
3. Verify data format and structure

## 🎉 Success Tips

1. **Good Training Data**: Ensure balanced, high-quality training images
2. **Regular Updates**: Retrain with new data periodically
3. **Confidence Thresholds**: Adjust based on your quality requirements
4. **Batch Processing**: Use for production environments
5. **Manual Review**: Always verify high-impact decisions

---

**🤖 Powered by PyTorch & Streamlit | Quality Detection AI v1.0**
