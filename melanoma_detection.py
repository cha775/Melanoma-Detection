import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops
from skimage import io, color, img_as_ubyte
from skimage.filters import sobel, threshold_otsu
from skimage.exposure import equalize_hist
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import joblib
import os
import glob
from pathlib import Path
from scipy import ndimage

# Define the root directory
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))

# Step 1: Load Dataset with Train/Test Split and Benign/Malignant Subfolders
def load_dataset(image_dir, max_samples=None, benign_folder='benign', malignant_folder='malignant'):
    # Define labels
    label_map = {
        benign_folder: -1,  # Benign
        malignant_folder: 1  # Malignant
    }
    
    X_binary = []
    y_binary = []
    X_subtype = []
    y_subtype = []
    
    # Load images from the specified directory (train or test)
    for label_name in [benign_folder, malignant_folder]:
        label_dir = Path(image_dir) / label_name
        if not label_dir.exists():
            print(f"Directory {label_dir} does not exist. Skipping...")
            continue
        
        image_paths = list(label_dir.glob('*.jpg'))
        if not image_paths:
            print(f"No images found in {label_dir}. Skipping...")
            continue
        
        # Increase the sample size
        if max_samples:
            image_paths = image_paths[:max_samples // 2]  # Balance classes
        
        for image_path in image_paths:
            try:
                # Preprocess and extract features
                processed_image, gray_image = preprocess_image(str(image_path))
                features = extract_features(processed_image, gray_image)
                
                # Binary classification
                label_binary = label_map[label_name]
                X_binary.append(features)
                y_binary.append(label_binary)
                
                # Subtype classification (for malignant cases)
                if label_binary == 1:
                    subtype = infer_subtype(features[:4])  # Use GLCM features for subtype inference
                    X_subtype.append(features)
                    y_subtype.append(subtype)
                
            except Exception as e:
                print(f"Error processing image {image_path}: {e}")
                continue
    
    if not X_binary:
        raise ValueError(f"No data loaded from {image_dir}. Ensure the directory contains images in {benign_folder} and {malignant_folder} subfolders.")
    
    return (np.array(X_binary), np.array(y_binary),
            np.array(X_subtype) if X_subtype else np.array([]),
            np.array(y_subtype) if y_subtype else np.array([]))

# Heuristic to Infer Subtypes Based on GLCM Features
def infer_subtype(glcm_features):
    contrast, homogeneity, energy, correlation = glcm_features
    
    # Heuristic rules based on feature ranges
    if contrast < 30 and homogeneity > 0.5:
        return 'LMM'  # Lentigo Maligna Melanoma: lower contrast, higher homogeneity
    elif contrast >= 30 and contrast < 50 and homogeneity >= 0.3:
        return 'SSM'  # Superficial Spreading Melanoma: moderate contrast and homogeneity
    elif contrast >= 50 and homogeneity < 0.3:
        return 'ALM'  # Acral Lentiginous Melanoma: high contrast, low homogeneity
    else:
        return 'NM'   # Nodular Melanoma: high contrast, lower homogeneity

# Step 2: Image Preprocessing
def preprocess_image(image_path):
    try:
        # Load the image
        image = io.imread(image_path)
        
        # Resize image to a standard size (224x224) to normalize feature extraction
        image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
        
        # Keep the color image for color features
        color_image = image.copy()
        
        # Convert to grayscale for edge detection and GLCM
        gray_image = color.rgb2gray(image)
        gray_image = img_as_ubyte(gray_image)
        
        # Median Filtering (to reduce noise)
        median_filtered = cv2.medianBlur(gray_image, 5)
        
        # Histogram Equalization
        hist_eq_image = equalize_hist(median_filtered)
        hist_eq_image = img_as_ubyte(hist_eq_image)
        
        # Otsu Thresholding
        thresh = threshold_otsu(hist_eq_image)
        binary_image = hist_eq_image > thresh
        
        # Sobel Edge Detection
        edge_sobel = sobel(binary_image)
        edge_sobel = img_as_ubyte(edge_sobel)
        
        return color_image, edge_sobel
    except Exception as e:
        raise Exception(f"Error processing image {image_path}: {e}")

# Step 3: Feature Extraction
def extract_features(color_image, edge_image):
    # 3.1 GLCM Features (from edge image)
    levels = 32
    quantized_image = (edge_image // (256 // levels)).astype(np.uint8)
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(quantized_image, distances=[1], angles=angles, levels=levels, symmetric=True, normed=True)
    
    contrast = np.mean(graycoprops(glcm, 'contrast'))
    homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))
    energy = np.mean(graycoprops(glcm, 'energy'))
    correlation = np.mean(graycoprops(glcm, 'correlation'))
    
    glcm_features = np.array([contrast, homogeneity, energy, correlation])
    
    # 3.2 Color Histograms (from color image)
    # Compute histograms for R, G, B channels
    hist_r = cv2.calcHist([color_image], [0], None, [16], [0, 256]).flatten()
    hist_g = cv2.calcHist([color_image], [1], None, [16], [0, 256]).flatten()
    hist_b = cv2.calcHist([color_image], [2], None, [16], [0, 256]).flatten()
    
    # Normalize histograms
    hist_r = hist_r / hist_r.sum()
    hist_g = hist_g / hist_g.sum()
    hist_b = hist_b / hist_b.sum()
    
    color_features = np.concatenate([hist_r, hist_g, hist_b])
    
    # 3.3 Asymmetry Feature
    # Convert edge image to binary mask
    thresh = threshold_otsu(edge_image)
    binary_mask = edge_image > thresh
    
    # Compute the center of mass
    com = ndimage.center_of_mass(binary_mask)
    if np.isnan(com[0]) or np.isnan(com[1]):
        asymmetry = 0  # Default if center of mass cannot be computed
    else:
        # Flip the mask horizontally and compute difference
        flipped_mask = np.fliplr(binary_mask)
        asymmetry = np.mean(np.abs(binary_mask - flipped_mask))
    
    # 3.4 Border Irregularity
    # Find contours in the binary mask
    contours, _ = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # Compute perimeter and area of the largest contour
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        area = cv2.contourArea(contour)
        if area > 0:
            # Compactness as a measure of border irregularity
            border_irregularity = (perimeter ** 2) / (4 * np.pi * area)
        else:
            border_irregularity = 0
    else:
        border_irregularity = 0
    
    # Combine all features
    features = np.concatenate([
        glcm_features,
        color_features,
        np.array([asymmetry, border_irregularity])
    ])
    
    return features

# Step 4: Train and Save Models
def train_and_save_models(train_dir=None):
    if train_dir:
        # Load training data with increased samples
        X_train_binary, y_train_binary, X_train_subtype, y_train_subtype = load_dataset(train_dir, max_samples=8000)
    else:
        # Fallback to synthetic data if dataset is not provided
        X_train_binary = np.array([
            [5.0, 0.85, 0.64, 0.80] + [0.1]*48 + [0.1, 1.0],   # Benign
            [44.8, 0.537, 0.19, 0.41] + [0.2]*48 + [0.3, 2.0], # SSM (Malignant)
            [50.0, 0.45, 0.15, 0.35] + [0.3]*48 + [0.4, 2.5],  # NM (Malignant)
            [30.0, 0.60, 0.30, 0.50] + [0.15]*48 + [0.2, 1.5], # LMM (Malignant)
            [60.0, 0.40, 0.10, 0.30] + [0.25]*48 + [0.35, 3.0] # ALM (Malignant)
        ])
        y_train_binary = np.array([-1, 1, 1, 1, 1])  # -1: Benign, 1: Malignant
        
        X_train_subtype = np.array([
            [44.8, 0.537, 0.19, 0.41] + [0.2]*48 + [0.3, 2.0], # SSM
            [50.0, 0.45, 0.15, 0.35] + [0.3]*48 + [0.4, 2.5],  # NM
            [30.0, 0.60, 0.30, 0.50] + [0.15]*48 + [0.2, 1.5], # LMM
            [60.0, 0.40, 0.10, 0.30] + [0.25]*48 + [0.35, 3.0] # ALM
        ])
        y_train_subtype = np.array(['SSM', 'NM', 'LMM', 'ALM'])
    
    # 4.1 Train Binary SVM (Non-Linear with tuned hyperparameters)
    scaler_binary = StandardScaler()
    X_train_binary_scaled = scaler_binary.fit_transform(X_train_binary)
    svm_binary = SVC(kernel='rbf', C=10.0, gamma=0.01, class_weight='balanced', probability=True)
    svm_binary.fit(X_train_binary_scaled, y_train_binary)
    
    # Save Binary SVM and Scaler with absolute paths
    joblib.dump(svm_binary, os.path.join(ROOT_DIR, 'svm_binary_model.pkl'))
    joblib.dump(scaler_binary, os.path.join(ROOT_DIR, 'scaler_binary.pkl'))
    print("Binary SVM model and scaler saved.")
    
    # 4.2 Train Subtype SVM (Non-Linear, RBF Kernel)
    scaler_subtype = StandardScaler()
    svm_subtype = SVC(kernel='rbf', C=10.0, gamma=0.01, decision_function_shape='ovo', probability=True, class_weight='balanced')
    if len(X_train_subtype) > 0 and len(np.unique(y_train_subtype)) > 1:
        X_train_subtype_scaled = scaler_subtype.fit_transform(X_train_subtype)
        svm_subtype.fit(X_train_subtype_scaled, y_train_subtype)
    else:
        # Fallback to synthetic data if no subtype data is available
        X_train_subtype_scaled = scaler_subtype.fit_transform(X_train_subtype)
        svm_subtype.fit(X_train_subtype_scaled, y_train_subtype)
    
    # Save Subtype SVM and Scaler with absolute paths
    joblib.dump(svm_subtype, os.path.join(ROOT_DIR, 'svm_subtype_model.pkl'))
    joblib.dump(scaler_subtype, os.path.join(ROOT_DIR, 'scaler_subtype.pkl'))
    print("Subtype SVM model and scaler saved.")

# Step 5: Load Models and Predict
def predict_melanoma(image_path):
    # Load the trained models and scalers using absolute paths
    try:
        svm_binary = joblib.load(os.path.join(ROOT_DIR, 'svm_binary_model.pkl'))
        scaler_binary = joblib.load(os.path.join(ROOT_DIR, 'scaler_binary.pkl'))
        svm_subtype = joblib.load(os.path.join(ROOT_DIR, 'svm_subtype_model.pkl'))
        scaler_subtype = joblib.load(os.path.join(ROOT_DIR, 'scaler_subtype.pkl'))
    except FileNotFoundError:
        print("Trained models not found. Training models now...")
        train_and_save_models()
        svm_binary = joblib.load(os.path.join(ROOT_DIR, 'svm_binary_model.pkl'))
        scaler_binary = joblib.load(os.path.join(ROOT_DIR, 'scaler_binary.pkl'))
        svm_subtype = joblib.load(os.path.join(ROOT_DIR, 'svm_subtype_model.pkl'))
        scaler_subtype = joblib.load(os.path.join(ROOT_DIR, 'scaler_subtype.pkl'))
    
    # Preprocess the image and extract features
    color_image, edge_image = preprocess_image(image_path)
    features = extract_features(color_image, edge_image)
    
    # 5.1 Binary Classification (Benign vs. Malignant)
    features_scaled_binary = scaler_binary.transform([features])
    binary_pred = svm_binary.predict(features_scaled_binary)[0]
    binary_result = "Malignant" if binary_pred == 1 else "Benign"
    
    # 5.2 Subtype Classification (if Malignant)
    subtype_result = None
    if binary_pred == 1:
        features_scaled_subtype = scaler_subtype.transform([features])
        subtype_pred = svm_subtype.predict(features_scaled_subtype)[0]
        subtype_result = subtype_pred
    
    return features, binary_result, subtype_result