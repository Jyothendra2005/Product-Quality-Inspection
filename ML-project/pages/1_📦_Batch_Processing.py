import streamlit as st
import torch
from model_utils import get_model, get_transforms
from PIL import Image
import pandas as pd
import zipfile
import io
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

def load_model():
    """Load the trained model"""
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = get_model()
        model.load_state_dict(torch.load('best_model.pth', map_location=device))
        model.eval()
        model = model.to(device)
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

def predict_batch(images, model, device):
    """Process multiple images"""
    results = []
    transform = get_transforms(train=False)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, (filename, image) in enumerate(images):
        status_text.text(f'Processing {filename}... ({i+1}/{len(images)})')
        
        try:
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            tensor = transform(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(tensor)
                probs = torch.softmax(output, dim=1)[0]
                predicted_class = torch.argmax(probs).item()
                confidence = probs[predicted_class].item()
            
            results.append({
                'filename': filename,
                'prediction': 'Defect' if predicted_class == 1 else 'Good',
                'confidence': confidence,
                'good_prob': probs[0].item(),
                'defect_prob': probs[1].item(),
                'status': 'Success'
            })
            
        except Exception as e:
            results.append({
                'filename': filename,
                'prediction': 'Error',
                'confidence': 0.0,
                'good_prob': 0.0,
                'defect_prob': 0.0,
                'status': f'Error: {str(e)}'
            })
        
        progress_bar.progress((i + 1) / len(images))
    
    status_text.text('Processing complete!')
    return results

def create_batch_summary_chart(df):
    """Create summary charts for batch results"""
    
    # Count by prediction
    prediction_counts = df['prediction'].value_counts()
    
    # Create subplot
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=prediction_counts.index,
        y=prediction_counts.values,
        marker_color=['#28a745' if x == 'Good' else '#dc3545' if x == 'Defect' else '#6c757d' 
                     for x in prediction_counts.index],
        text=prediction_counts.values,
        textposition='auto',
    ))
    
    fig.update_layout(
        title="Batch Processing Results Summary",
        xaxis_title="Prediction",
        yaxis_title="Count",
        showlegend=False,
        height=400
    )
    
    return fig

def create_confidence_distribution(df):
    """Create confidence distribution chart"""
    fig = px.histogram(
        df, 
        x='confidence', 
        color='prediction',
        title="Confidence Distribution",
        nbins=20,
        color_discrete_map={'Good': '#28a745', 'Defect': '#dc3545'}
    )
    
    fig.update_layout(height=400)
    return fig

def batch_processing_page():
    st.header("📦 Batch Processing")
    st.markdown("Upload multiple images or a ZIP file for batch quality analysis.")
    
    # Load model
    model, device = load_model()
    if model is None:
        st.error("Please train the model first!")
        return
    
    # Upload options
    upload_option = st.radio(
        "Choose upload method:",
        ["Multiple Images", "ZIP File"],
        horizontal=True
    )
    
    if upload_option == "Multiple Images":
        uploaded_files = st.file_uploader(
            "Choose image files",
            type=['png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            help="Select multiple images for batch processing"
        )
        
        if uploaded_files:
            images = [(file.name, Image.open(file)) for file in uploaded_files]
        else:
            images = []
            
    else:  # ZIP File
        uploaded_zip = st.file_uploader(
            "Choose a ZIP file containing images",
            type=['zip'],
            help="Upload a ZIP file with images inside"
        )
        
        images = []
        if uploaded_zip:
            try:
                with zipfile.ZipFile(uploaded_zip, 'r') as zip_file:
                    image_files = [f for f in zip_file.namelist() 
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    
                    for filename in image_files:
                        with zip_file.open(filename) as file:
                            image = Image.open(file)
                            images.append((filename, image.copy()))
                    
                    st.success(f"Found {len(images)} images in ZIP file")
            except Exception as e:
                st.error(f"Error reading ZIP file: {str(e)}")
    
    if images:
        st.info(f"Ready to process {len(images)} images")
        
        # Preview first few images
        if st.checkbox("Show image preview"):
            cols = st.columns(min(4, len(images)))
            for i, (filename, image) in enumerate(images[:4]):
                with cols[i]:
                    st.image(image, caption=filename, use_container_width=True)
            if len(images) > 4:
                st.info(f"... and {len(images) - 4} more images")
        
        # Process button
        if st.button("🚀 Start Batch Processing", type="primary"):
            st.markdown("---")
            st.subheader("Processing Results")
            
            # Process images
            results = predict_batch(images, model, device)
            
            # Create DataFrame
            df = pd.DataFrame(results)
            
            # Summary statistics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_processed = len(df[df['status'] == 'Success'])
                st.metric("Total Processed", total_processed)
            
            with col2:
                good_count = len(df[df['prediction'] == 'Good'])
                st.metric("Good Quality", good_count)
            
            with col3:
                defect_count = len(df[df['prediction'] == 'Defect'])
                st.metric("Defects Found", defect_count)
            
            with col4:
                avg_confidence = df[df['status'] == 'Success']['confidence'].mean()
                st.metric("Avg Confidence", f"{avg_confidence:.1%}")
            
            # Charts
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                fig1 = create_batch_summary_chart(df)
                st.plotly_chart(fig1, use_container_width=True)
            
            with col_chart2:
                fig2 = create_confidence_distribution(df[df['status'] == 'Success'])
                st.plotly_chart(fig2, use_container_width=True)
            
            # Detailed results table
            st.subheader("📋 Detailed Results")
            
            # Filter options
            filter_col1, filter_col2 = st.columns(2)
            with filter_col1:
                prediction_filter = st.selectbox(
                    "Filter by prediction:",
                    ["All", "Good", "Defect", "Error"]
                )
            
            with filter_col2:
                confidence_threshold = st.slider(
                    "Minimum confidence:",
                    0.0, 1.0, 0.0, 0.1
                )
            
            # Apply filters
            filtered_df = df.copy()
            if prediction_filter != "All":
                filtered_df = filtered_df[filtered_df['prediction'] == prediction_filter]
            
            filtered_df = filtered_df[filtered_df['confidence'] >= confidence_threshold]
            
            # Display table
            st.dataframe(
                filtered_df,
                use_container_width=True,
                column_config={
                    "confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        help="Prediction confidence",
                        min_value=0,
                        max_value=1,
                    ),
                    "good_prob": st.column_config.NumberColumn(
                        "Good Probability",
                        help="Probability of good quality",
                        format="%.3f"
                    ),
                    "defect_prob": st.column_config.NumberColumn(
                        "Defect Probability", 
                        help="Probability of defect",
                        format="%.3f"
                    )
                }
            )
            
            # Download results
            st.subheader("💾 Download Results")
            
            # Create CSV
            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            csv_data = csv_buffer.getvalue()
            
            # Add timestamp to filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            st.download_button(
                label="📄 Download Results as CSV",
                data=csv_data,
                file_name=f"quality_analysis_results_{timestamp}.csv",
                mime="text/csv",
                help="Download the complete results as a CSV file"
            )
            
            # Defects only CSV
            defects_df = df[df['prediction'] == 'Defect']
            if not defects_df.empty:
                defects_csv = defects_df.to_csv(index=False)
                st.download_button(
                    label="⚠️ Download Defects Only",
                    data=defects_csv,
                    file_name=f"defects_only_{timestamp}.csv",
                    mime="text/csv",
                    help="Download only the items identified as defects"
                )

if __name__ == "__main__":
    st.set_page_config(page_title="Batch Processing", page_icon="📦", layout="wide")
    batch_processing_page()
