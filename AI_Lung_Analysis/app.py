# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from image_processing import (
    load_and_validate_image,
    preprocess_and_enhance,
    perform_frequency_analysis,
    segment_lungs,
    extract_features,
    IntelligentClassifier
)

# Page Configuration
st.set_page_config(page_title="Intelligent Lung Analysis System", layout="wide")

st.title("🫁 AI-Based Intelligent Image Processing and Analysis System")
st.write("An implementation matching the 8-Stage End-to-End Workflow for Lung Scan Analysis.")

# Initialize AI Classifier
@st.cache_resource
def get_classifier():
    clf = IntelligentClassifier()
    train_acc, test_acc = clf.train_baseline()
    return clf, train_acc, test_acc

classifier, train_acc, test_acc = get_classifier()

# ==========================================
# SIDEBAR - STAGE 1: Image Acquisition
# ==========================================
st.sidebar.header("Stage 1: Image Acquisition")
uploaded_file = st.sidebar.file_uploader("Upload Lung X-Ray / CT Scan", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # 1. Image Reading & Validation
    file_bytes = uploaded_file.read()
    try:
        img, report = load_and_validate_image(file_bytes)
        st.sidebar.success("Image Loaded Successfully")
        
        # Display validation table
        st.sidebar.subheader("Validation Report")
        for key, value in report.items():
            st.sidebar.text(f"{key}: {value}")
            
    except Exception as e:
        st.sidebar.error(f"Validation Error: {str(e)}")
        img = None
else:
    st.sidebar.info("Upload an image file to begin analysis.")
    img = None

if img is not None:
    # RUN THROUGH ALL PIPELINE STAGES
    # STAGE 2: Preprocessing
    preprocessed = preprocess_and_enhance(img)
    
    # STAGE 3: Frequency Domain
    mag_spectrum, lpf_img, hpf_img = perform_frequency_analysis(preprocessed['enhanced'])
    
    # STAGE 4: Segmentation
    thresh, edges, mask, segmented_lungs = segment_lungs(preprocessed['enhanced'])
    
    # STAGE 5: Feature Extraction
    features = extract_features(preprocessed['enhanced'], mask)
    
    # STAGE 6: Intelligent Analytics
    class_label, confidence = classifier.predict_image_class(features)

    # ==========================================
    # STAGE 7: Integration & Dashboard Tabs
    # ==========================================
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🎨 Preprocessing & Contrast", 
        "⚡ Frequency Analysis", 
        "🧩 Segmentation", 
        "📊 Extracted Features", 
        "🤖 AI Diagnostics",
        "🏁 System Evaluation"
    ])
    
    # TAB 1: Preprocessing & Contrast
    with tab1:
        st.header("Stage 2: Image Preprocessing & Enhancement")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(preprocessed['resized'], caption="Original (Resized to 256x256)", use_container_width=True)
        with col2:
            st.image(preprocessed['enhanced'], caption="Enhanced (CLAHE Applied)", use_container_width=True)
        with col3:
            st.image(preprocessed['sharpened'], caption="Denoised & Sharpened", use_container_width=True)
            
    # TAB 2: Frequency Domain Analysis
    with tab2:
        st.header("Stage 3: Frequency-Domain DFT Spectrum")
        col1, col2, col3 = st.columns(3)
        with col1:
            # Map frequency spectrum log scale for visual feedback
            fig, ax = plt.subplots()
            ax.imshow(mag_spectrum, cmap='gray')
            ax.axis('off')
            st.pyplot(fig)
            st.caption("Centered Magnitude FFT Spectrum")
        with col2:
            st.image(np.clip(lpf_img, 0, 255).astype(np.uint8), caption="Low-Pass Filtered (Smoothed/Compressed)", use_container_width=True)
        with col3:
            st.image(np.clip(hpf_img, 0, 255).astype(np.uint8), caption="High-Pass Filtered (Structure / Fine Detail)", use_container_width=True)

    # TAB 3: Segmentation Workflow
    with tab3:
        st.header("Stage 4: Lung Cavity Region Segmentation")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(thresh, caption="Inverse Otsu Thresholding", use_container_width=True)
        with col2:
            st.image(mask, caption="Extracted Morphological Mask", use_container_width=True)
        with col3:
            st.image(segmented_lungs, caption="Segmented Lung Parenchyma", use_container_width=True)

    # TAB 4: Extracted Features Showcase
    with tab4:
        st.header("Stage 5: Shape, Intensity & Texture Descriptors")
        st.markdown("Below are the mathematical descriptors computed from the processed lung segments:")
        
        feat_df = pd.DataFrame(features.items(), columns=["Feature Descriptor", "Calculated Value"])
        st.dataframe(feat_df.style.format({"Calculated Value": "{:.4f}"}))
        
        # Download features report as CSV
        csv_data = feat_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="💾 Export Features as CSV",
            data=csv_data,
            file_name="extracted_lung_features.csv",
            mime="text/csv"
        )

    # TAB 5: AI Diagnostics Output
    with tab5:
        st.header("Stage 6: Intelligent Predictive Diagnostics")
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="AI Diagnostic Classifier Label", value=class_label)
            st.metric(label="Confidence Level", value=f"{confidence * 100:.2f}%")
        with col2:
            st.info("The prediction engine extracts anatomical boundaries and intensity variance to distinguish robust lung shapes (Normal) from cloudy/infiltrate segments (Abnormal).")

    # TAB 6: Final Evaluation Summary
    with tab6:
        st.header("Stage 8: Final Evaluation & Validation Summary")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Model Performance Metrics")
            st.write(f"**Random Forest Baseline Training Accuracy:** {train_acc * 100:.1f}%")
            st.write(f"**Random Forest Out-of-Sample Test Accuracy:** {test_acc * 100:.1f}%")
        with col2:
            st.subheader("Limitations & Discussion")
            st.markdown(
                """
                1. **Data Constraints**: Relying purely on traditional geometric descriptors might overlook deep semantic features captured by standard Convolutional Neural Networks (CNNs).
                2. **Resolution Downscaling**: Shrinking scans to 256x256 enhances real-time system speed but may discard subtle visual patterns of early lung diseases.
                3. **Suggested Mitigation**: Transition to a hybrid approach where traditional descriptors are coupled with deep feature backbones (e.g., MobileNetV2).
                """
            )