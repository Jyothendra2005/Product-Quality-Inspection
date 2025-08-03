import streamlit as st
import torch
import os
from model_utils import get_model
import plotly.graph_objects as go
from datetime import datetime

def model_info_page():
    st.header("🤖 Model Information")
    st.markdown("Detailed information about the Quality Detection AI model.")
    
    # Model Status
    st.subheader("📊 Model Status")
    
    col1, col2, col3 = st.columns(3)
    
    # Check if model exists
    model_exists = os.path.exists('best_model.pth')
    
    with col1:
        if model_exists:
            st.success("✅ Model Available")
            model_size = os.path.getsize('best_model.pth') / (1024 * 1024)  # MB
            st.metric("Model Size", f"{model_size:.1f} MB")
        else:
            st.error("❌ Model Not Found")
            st.info("Train the model first: `python trainer.py`")
    
    with col2:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        st.info(f"🖥️ Device: {device}")
        if torch.cuda.is_available():
            st.metric("GPU Memory", f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            st.metric("CPU Cores", os.cpu_count())
    
    with col3:
        pytorch_version = torch.__version__
        st.info(f"🔧 PyTorch: {pytorch_version}")
        if model_exists:
            mod_time = datetime.fromtimestamp(os.path.getmtime('best_model.pth'))
            st.metric("Last Updated", mod_time.strftime("%Y-%m-%d"))
    
    # Model Architecture
    st.subheader("🏗️ Model Architecture")
    
    col_arch1, col_arch2 = st.columns([2, 1])
    
    with col_arch1:
        st.markdown("""
        ### EfficientNet-B0 Architecture
        
        **Base Model**: EfficientNet-B0 (Pre-trained on ImageNet)
        
        **Key Features**:
        - **Compound Scaling**: Balances depth, width, and resolution
        - **Mobile-Friendly**: Optimized for efficiency
        - **Transfer Learning**: Leverages ImageNet knowledge
        
        **Model Layers**:
        1. **Feature Extractor**: EfficientNet-B0 backbone (frozen early layers)
        2. **Classifier Head**: 
           - Dropout (0.5) for regularization
           - Linear layer (1280 → 2 classes)
        
        **Input Specifications**:
        - **Image Size**: 224 × 224 pixels
        - **Channels**: RGB (3 channels)
        - **Normalization**: ImageNet statistics
        """)
    
    with col_arch2:
        # Create a simple architecture diagram
        fig = go.Figure()
        
        # Define layers
        layers = [
            "Input\n(224×224×3)",
            "EfficientNet-B0\nBackbone",
            "Global Average\nPooling",
            "Dropout\n(0.5)",
            "Linear\n(1280→2)",
            "Softmax\nOutput"
        ]
        
        y_positions = list(range(len(layers)))
        
        # Add boxes for each layer
        for i, layer in enumerate(layers):
            fig.add_shape(
                type="rect",
                x0=-0.5, x1=0.5,
                y0=i-0.3, y1=i+0.3,
                fillcolor="lightblue" if i % 2 == 0 else "lightgreen",
                line=dict(color="black", width=1)
            )
            
            fig.add_annotation(
                x=0, y=i,
                text=layer,
                showarrow=False,
                font=dict(size=10)
            )
            
            # Add arrows
            if i < len(layers) - 1:
                fig.add_annotation(
                    x=0, y=i+0.5,
                    text="↓",
                    showarrow=False,
                    font=dict(size=20)
                )
        
        fig.update_layout(
            title="Model Architecture",
            xaxis=dict(visible=False, range=[-1, 1]),
            yaxis=dict(visible=False, range=[-1, len(layers)]),
            height=400,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Training Configuration
    st.subheader("⚙️ Training Configuration")
    
    training_config = {
        "Optimizer": "Adam",
        "Learning Rate": "1e-3 (with StepLR decay)",
        "Loss Function": "CrossEntropyLoss (weighted)",
        "Batch Size": "Adaptive (min 2 for small datasets)",
        "Data Augmentation": "RandomCrop, Flip, Rotation, ColorJitter",
        "Regularization": "Dropout (0.5), Weight Decay (1e-4)",
        "Early Stopping": "Available in improved trainer",
        "Class Weights": "Balanced based on data distribution"
    }
    
    config_df = st.dataframe(
        training_config.items(),
        column_config={
            0: "Parameter",
            1: "Value"
        },
        hide_index=True,
        use_container_width=True
    )
    
    # Performance Metrics
    st.subheader("📈 Performance Metrics")
    
    st.markdown("""
    ### Key Metrics Tracked:
    
    - **Defect Recall**: Primary metric for catching defects
    - **Overall Accuracy**: General classification performance  
    - **F1-Score**: Balanced precision and recall
    - **Confusion Matrix**: Detailed error analysis
    - **Training Loss**: Model convergence tracking
    
    ### Target Performance:
    - **Defect Recall**: >90% (High sensitivity to defects)
    - **False Positive Rate**: <10% (Minimize good items marked as defects)
    - **Overall Accuracy**: >85%
    """)
    
    # Model Improvements
    st.subheader("🚀 Recent Improvements")
    
    improvements = [
        "✅ Fixed sklearn precision warnings with zero_division parameter",
        "✅ Optimized batch size for small datasets",
        "✅ Added learning rate scheduling with decay",
        "✅ Enhanced data augmentation pipeline",
        "✅ Separate transforms for training and validation",
        "✅ Added model regularization (dropout, weight decay)",
        "✅ Implemented early stopping in improved trainer",
        "✅ Created comprehensive web interface",
        "✅ Added batch processing capabilities"
    ]
    
    for improvement in improvements:
        st.markdown(improvement)
    
    # Usage Instructions
    st.subheader("📖 Usage Instructions")
    
    tab1, tab2, tab3 = st.tabs(["Training", "Inference", "Web App"])
    
    with tab1:
        st.markdown("""
        ### Training the Model
        
        ```bash
        # Basic training (10 epochs)
        python trainer.py
        
        # Improved training with early stopping
        python trainer_improved.py
        
        # Data augmentation (if needed)
        python data_augmentation.py
        ```
        
        **Training Data Structure**:
        ```
        data/
        ├── train/
        │   ├── good/
        │   │   ├── image1.png
        │   │   └── image2.png
        │   └── defect/
        │       ├── i1.png
        │       └── i2.png
        └── val/
            ├── good/
            │   └── image.png
            └── defect/
                └── image.png
        ```
        """)
    
    with tab2:
        st.markdown("""
        ### Single Image Inference
        
        ```bash
        # Command line inference
        python infer.py path/to/image.jpg
        ```
        
        ```python
        # Python code example
        from model_utils import get_model, get_transforms
        import torch
        from PIL import Image
        
        # Load model
        model = get_model()
        model.load_state_dict(torch.load('best_model.pth'))
        model.eval()
        
        # Process image
        transform = get_transforms(train=False)
        image = Image.open('image.jpg').convert('RGB')
        tensor = transform(image).unsqueeze(0)
        
        # Predict
        with torch.no_grad():
            output = model(tensor)
            probs = torch.softmax(output, dim=1)[0]
            prediction = torch.argmax(probs).item()
        ```
        """)
    
    with tab3:
        st.markdown("""
        ### Web Application
        
        ```bash
        # Start the web app
        streamlit run app.py
        ```
        
        **Features**:
        - 🖼️ Single image upload and analysis
        - 📦 Batch processing for multiple images
        - 📊 Interactive confidence charts
        - 💾 Download results as CSV
        - 📱 Mobile-responsive design
        - 🎯 Real-time predictions
        
        **Pages**:
        - **Main**: Single image analysis
        - **Batch Processing**: Multiple image analysis
        - **Model Info**: This page with model details
        """)
    
    # Troubleshooting
    with st.expander("🔧 Troubleshooting"):
        st.markdown("""
        ### Common Issues & Solutions
        
        **Model not found error**:
        - Make sure you've trained the model: `python trainer.py`
        - Check that `best_model.pth` exists in the project directory
        
        **Out of memory error**:
        - Reduce batch size in trainer.py
        - Use CPU instead of GPU: set device to 'cpu'
        
        **Poor performance**:
        - Add more training data
        - Run data augmentation: `python data_augmentation.py`
        - Use the improved trainer: `python trainer_improved.py`
        
        **Import errors**:
        - Install requirements: `pip install -r requirements.txt`
        - Check Python environment is activated
        
        **Web app issues**:
        - Make sure Streamlit is installed: `pip install streamlit`
        - Check port availability (default: 8501)
        """)

if __name__ == "__main__":
    st.set_page_config(page_title="Model Info", page_icon="🤖", layout="wide")
    model_info_page()
