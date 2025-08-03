import streamlit as st
import torch
from model_utils import get_model, get_transforms
from PIL import Image
import numpy as np
import io

# Configure page
st.set_page_config(
    page_title="Quality Detection AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .prediction-good {
        background-color: #d4edda;
        border: 2px solid #c3e6cb;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .prediction-defect {
        background-color: #f8d7da;
        border: 2px solid #f5c6cb;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model (cached for performance)"""
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = get_model()
        model.load_state_dict(torch.load('best_model.pth', map_location=device))
        model.eval()
        model = model.to(device)
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.error("Make sure you have trained the model first by running: python trainer.py")
        return None, None

def predict_image(image, model, device):
    """Make prediction on uploaded image"""
    try:
        # Get transforms for inference (no augmentation)
        transform = get_transforms(train=False)
        
        # Preprocess image
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        tensor = transform(image).unsqueeze(0).to(device)
        
        # Make prediction
        with torch.no_grad():
            output = model(tensor)
            probs = torch.softmax(output, dim=1)[0]
            predicted_class = torch.argmax(probs).item()
            confidence = probs[predicted_class].item()
            
        return predicted_class, confidence, probs.cpu().numpy()
    
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None, None, None

def create_simple_bar_chart(probs, class_names):
    """Create a simple confidence chart using Streamlit built-in charts"""
    import pandas as pd
    
    chart_data = pd.DataFrame({
        'Class': class_names,
        'Confidence': probs
    })
    
    st.bar_chart(chart_data.set_index('Class'))

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Quality Detection AI</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🛠️ Model Information")
        
        # Load model
        model, device = load_model()
        
        if model is not None:
            st.success("✅ Model loaded successfully!")
            st.info(f"🖥️ Device: {device}")
            
            # Model details
            st.markdown("### 📊 Model Details")
            st.markdown("""
            - **Architecture**: EfficientNet-B0
            - **Classes**: Good, Defect
            - **Input Size**: 224x224
            - **Framework**: PyTorch
            """)
            
            # Instructions
            st.markdown("### 📝 Instructions")
            st.markdown("""
            1. Upload an image using the file uploader
            2. Wait for the AI to analyze the image
            3. View the prediction and confidence scores
            4. Check the detailed analysis below
            """)
            
        else:
            st.error("❌ Model not loaded!")
            st.markdown("Please train the model first:")
            st.code("python trainer.py", language="bash")
            return
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg'],
            help="Upload an image to analyze its quality"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Image details
            st.markdown("### 📋 Image Details")
            col_info1, col_info2 = st.columns(2)
            with col_info1:
                st.markdown(f"**Size**: {image.size}")
                st.markdown(f"**Mode**: {image.mode}")
            with col_info2:
                st.markdown(f"**Format**: {uploaded_file.type}")
                st.markdown(f"**File Size**: {len(uploaded_file.getvalue()) / 1024:.1f} KB")
    
    with col2:
        st.header("🎯 Prediction Results")
        
        if uploaded_file is not None and model is not None:
            # Make prediction
            with st.spinner("🔄 Analyzing image..."):
                predicted_class, confidence, probs = predict_image(image, model, device)
            
            if predicted_class is not None:
                class_names = ['Good', 'Defect']
                prediction_label = class_names[predicted_class]
                
                # Display main prediction
                if predicted_class == 0:  # Good
                    st.markdown(f"""
                    <div class="prediction-good">
                        <h2>✅ GOOD Quality</h2>
                        <h3>Confidence: {confidence:.1%}</h3>
                        <p>The AI model predicts this item has <strong>good quality</strong>.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:  # Defect
                    st.markdown(f"""
                    <div class="prediction-defect">
                        <h2>❌ DEFECT Detected</h2>
                        <h3>Confidence: {confidence:.1%}</h3>
                        <p>The AI model has detected a <strong>defect</strong> in this item.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Confidence metrics
                st.markdown("### 📊 Detailed Confidence Scores")
                
                col_metric1, col_metric2 = st.columns(2)
                with col_metric1:
                    st.metric(
                        label="Good Quality",
                        value=f"{probs[0]:.1%}",
                        delta=f"{probs[0] - 0.5:.1%}" if probs[0] > 0.5 else None
                    )
                
                with col_metric2:
                    st.metric(
                        label="Defect",
                        value=f"{probs[1]:.1%}",
                        delta=f"{probs[1] - 0.5:.1%}" if probs[1] > 0.5 else None
                    )
        
        else:
            st.info("👆 Please upload an image to get started!")
    
    # Bottom section - Simple Charts
    if uploaded_file is not None and model is not None and predicted_class is not None:
        st.markdown("---")
        st.header("📈 Confidence Analysis")
        
        col_chart1, col_chart2 = st.columns([2, 1])
        
        with col_chart1:
            # Simple confidence chart using Streamlit built-in
            st.markdown("### 📊 Confidence Scores")
            create_simple_bar_chart(probs, class_names)
        
        with col_chart2:
            st.markdown("### 🔍 Analysis Summary")
            
            # Determine prediction strength
            max_confidence = max(probs)
            if max_confidence > 0.9:
                strength = "Very High"
                color = "🟢"
            elif max_confidence > 0.7:
                strength = "High"
                color = "🟡"
            else:
                strength = "Low"
                color = "🟠"
            
            st.markdown(f"""
            <div class="metric-card">
                <strong>Prediction Strength:</strong><br>
                {color} {strength} ({max_confidence:.1%})
            </div>
            """, unsafe_allow_html=True)
            
            # Recommendation
            if predicted_class == 1 and confidence > 0.7:
                st.warning("⚠️ **Recommendation**: This item should be inspected further or rejected.")
            elif predicted_class == 0 and confidence > 0.7:
                st.success("✅ **Recommendation**: This item appears to meet quality standards.")
            else:
                st.info("ℹ️ **Recommendation**: Manual inspection recommended due to low confidence.")
            
            # Progress bars for visual confidence
            st.markdown("### 📊 Visual Confidence")
            st.markdown("**Good Quality:**")
            st.progress(probs[0])
            st.markdown("**Defect Probability:**")
            st.progress(probs[1])
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; margin-top: 2rem;'>
        <p>🤖 Powered by PyTorch & Streamlit | Quality Detection AI v1.0</p>
        <p>Model trained on EfficientNet-B0 architecture</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
