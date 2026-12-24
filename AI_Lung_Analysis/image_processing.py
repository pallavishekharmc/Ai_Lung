# image_processing.py
import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import os

# ==========================================
# STAGE 1: Image Acquisition & Validation
# ==========================================
def load_and_validate_image(file_path_or_bytes):
    """
    Reads an image and validates its properties: type, dimensions, and channels.
    """
    # Read image from bytes (for Streamlit upload) or file path
    if isinstance(file_path_or_bytes, bytes):
        nparr = np.frombuffer(file_path_or_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(file_path_or_bytes)
        
    if img is None:
        raise ValueError("Invalid image file format or damaged file.")
        
    h, w, c = img.shape
    validation_report = {
        "Dimensions": f"{w}x{h}",
        "Channels": c,
        "Data Type": str(img.dtype),
        "Size (KB)": round(img.nbytes / 1024, 2),
        "Status": "Passed" if c == 3 else "Failed (Expected 3 channels)"
    }
    return img, validation_report


# ==========================================
# STAGE 2: Preprocessing and Enhancement
# ==========================================
def preprocess_and_enhance(img, target_size=(256, 256)):
    """
    Resizes, converts color spaces, enhances contrast, and applies denoising/sharpening.
    """
    # 1. Resize
    resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    
    # 2. Color conversion
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    
    # 3. Contrast enhancement using CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced_gray = clahe.apply(gray)
    
    # 4. Smoothing / Denoising (Gaussian Blur)
    denoised = cv2.GaussianBlur(enhanced_gray, (5, 5), 0)
    
    # 5. Sharpening (Unsharp masking technique)
    gaussian_blur = cv2.GaussianBlur(denoised, (5, 5), 1.0)
    sharpened = cv2.addWeighted(denoised, 1.5, gaussian_blur, -0.5, 0)
    
    return {
        "resized": resized,
        "gray": gray,
        "hsv": hsv,
        "enhanced": enhanced_gray,
        "denoised": denoised,
        "sharpened": sharpened
    }


# ==========================================
# STAGE 3: Frequency Analysis
# ==========================================
def perform_frequency_analysis(gray_img):
    """
    Performs 2D Fast Fourier Transform (FFT) and demonstrates low/high-pass filtering.
    """
    # 1. Compute 2D FFT
    dft = np.fft.fft2(gray_img)
    dft_shift = np.fft.fftshift(dft)
    magnitude_spectrum = 20 * np.log(np.abs(dft_shift) + 1)
    
    # 2. Create Low-Pass Filter (LPF) mask to demonstrate compression/smoothing
    rows, cols = gray_img.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    r = 30  # Cut-off frequency radius
    cv2.circle(mask, (ccol, crow), r, 1, -1)
    
    # Apply LPF mask and inverse DFT
    fshift_lpf = dft_shift * mask
    f_ishift = np.fft.ifftshift(fshift_lpf)
    img_back_lpf = np.fft.ifft2(f_ishift)
    img_back_lpf = np.abs(img_back_lpf)
    
    # 3. High-Pass Filter (HPF) mask for edge boost
    mask_hpf = 1 - mask
    fshift_hpf = dft_shift * mask_hpf
    f_ishift_hpf = np.fft.ifftshift(fshift_hpf)
    img_back_hpf = np.fft.ifft2(f_ishift_hpf)
    img_back_hpf = np.abs(img_back_hpf)

    return magnitude_spectrum, img_back_lpf, img_back_hpf


# ==========================================
# STAGE 4: Segmentation
# ==========================================
def segment_lungs(gray_img):
    """
    Segments lung regions using global thresholding, Canny edge detection, and morphology.
    """
    # 1. Adaptive Thresholding
    thresh = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    
    # 2. Canny Edge Detection
    edges = cv2.Canny(gray_img, 50, 150)
    
    # 3. Morphology (Closing to fill small gaps, Opening to remove noise)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morphed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    morphed = cv2.morphologyEx(morphed, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # 4. Lung Contour Extraction (Select the largest symmetric lung shapes)
    contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(morphed)
    
    # Sort contours by area and keep the top 2 (usually represent left and right lung)
    if contours:
        sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
        cv2.drawContours(mask, sorted_contours, -1, 255, -1)
        
    segmented_lungs = cv2.bitwise_and(gray_img, gray_img, mask=mask)
    
    return thresh, edges, mask, segmented_lungs


# ==========================================
# STAGE 5: Feature Extraction
# ==========================================
def extract_features(gray_img, mask):
    """
    Extracts geometric, intensity-based, and texture descriptors from segmented regions.
    """
    features = {}
    
    # Mask area calculations
    lung_pixels = np.sum(mask == 255)
    total_pixels = mask.size
    ratio = lung_pixels / total_pixels
    
    features['lung_area_ratio'] = ratio
    
    # Contour shape parameters
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(largest_contour, True)
        area = cv2.contourArea(largest_contour)
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
        features['perimeter'] = perimeter
        features['circularity'] = circularity
    else:
        features['perimeter'] = 0
        features['circularity'] = 0
        
    # Color/Intensity metrics inside the segmented lungs
    lung_values = gray_img[mask == 255]
    if len(lung_values) > 0:
        features['mean_intensity'] = np.mean(lung_values)
        features['std_intensity'] = np.std(lung_values)
        features['skewness'] = float(pd.Series(lung_values).skew()) if len(lung_values) > 2 else 0
    else:
        features['mean_intensity'] = 0
        features['std_intensity'] = 0
        features['skewness'] = 0
        
    # Textural descriptors (Simplified Local Binary Pattern/Standard Deviation)
    mean, stddev = cv2.meanStdDev(gray_img)
    features['global_stddev'] = float(stddev[0,0])
    
    return features


# ==========================================
# STAGE 6: Intelligent Analytics (Classifier)
# ==========================================
class IntelligentClassifier:
    """
    Trains a feature-based classifier (Random Forest) to label images (e.g., Normal vs Abnormal).
    """
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=50, random_state=42)
        self.is_trained = False
        
    def train_baseline(self):
        """
        Simulates training using a synthetic feature bank (designed to reflect normal vs abnormal lung patterns).
        """
        # Create a mock dataset based on typical clinical ranges
        # Normal lungs: larger area ratio, uniform dark color.
        # Pneumonia/Infection: patchy gray regions, lower ratio, higher standard deviation.
        np.random.seed(42)
        X_normal = np.random.multivariate_normal([0.35, 300, 0.8, 80, 15], [[0.01, 0, 0, 0, 0], [0, 500, 0, 0, 0], [0, 0, 0.05, 0, 0], [0, 0, 0, 50, 0], [0, 0, 0, 0, 5]], 50)
        X_abnormal = np.random.multivariate_normal([0.22, 180, 0.4, 130, 35], [[0.01, 0, 0, 0, 0], [0, 500, 0, 0, 0], [0, 0, 0.05, 0, 0], [0, 0, 0, 50, 0], [0, 0, 0, 0, 5]], 50)
        
        X = np.vstack((X_normal, X_abnormal))
        y = np.array([0] * 50 + [1] * 50)  # 0: Normal, 1: Abnormal/Infected
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Performance evaluation metrics
        train_acc = self.model.score(X_train, y_train)
        test_acc = self.model.score(X_test, y_test)
        return train_acc, test_acc
        
    def predict_image_class(self, features_dict):
        """
        Predicts the label based on extracted real-time features.
        """
        if not self.is_trained:
            self.train_baseline()
            
        feature_vector = np.array([[
            features_dict.get('lung_area_ratio', 0.3),
            features_dict.get('perimeter', 200),
            features_dict.get('circularity', 0.6),
            features_dict.get('mean_intensity', 100),
            features_dict.get('std_intensity', 20)
        ]])
        
        prediction = self.model.predict(feature_vector)[0]
        probability = self.model.predict_proba(feature_vector)[0]
        
        label = "Normal/Healthy Lung" if prediction == 0 else "Abnormal (Possible Opacity / Consolidation)"
        return label, probability[prediction]