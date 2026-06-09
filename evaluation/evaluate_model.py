import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_curve, auc
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from melanoma_detection import load_dataset, train_and_save_models, preprocess_image, extract_features
import joblib
from pathlib import Path

# Define the root directory
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# Step 1: Generate Test Set from the Test Folder
def generate_test_set(test_dir, max_samples=1000, benign_folder='benign', malignant_folder='malignant'):
    # Load test data
    try:
        X_test, y_test_binary, X_test_subtype, y_test_subtype = load_dataset(
            test_dir, 
            max_samples, 
            benign_folder=benign_folder, 
            malignant_folder=malignant_folder
        )
        return X_test, y_test_binary, X_test_subtype
    except ValueError as e:
        print(f"Failed to load test data: {e}")
        raise

# Step 2: Evaluate Binary SVM
def evaluate_binary_svm(X_test, y_test_binary):
    try:
        # Load the binary SVM and scaler using absolute paths
        svm_binary = joblib.load(os.path.join(ROOT_DIR, 'svm_binary_model.pkl'))
        scaler_binary = joblib.load(os.path.join(ROOT_DIR, 'scaler_binary.pkl'))
    except PermissionError as e:
        raise PermissionError(f"Permission denied while loading model files: {e}. Ensure the files are not in use and you have read permissions.")
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Model file not found: {e}. Run the script to train and save the models first.")
    
    # Debug: Print model type
    print(f"Binary SVM model type: {type(svm_binary)}")
    
    # Check if X_test is empty
    if len(X_test) == 0:
        print("No test data available for evaluation.")
        return 0, 0, 0, 0
    
    # Scale the test features
    X_test_scaled = scaler_binary.transform(X_test)
    
    # Predict labels
    y_pred_binary = svm_binary.predict(X_test_scaled)
    
    # Compute classification metrics
    accuracy = accuracy_score(y_test_binary, y_pred_binary)
    f1 = f1_score(y_test_binary, y_pred_binary, pos_label=1)
    recall = recall_score(y_test_binary, y_pred_binary, pos_label=1)
    
    # Compute ROC and AUC
    try:
        y_scores = svm_binary.predict_proba(X_test_scaled)[:, 1]  # Probability of positive class (malignant)
    except AttributeError:
        print("Model does not support predict_proba. Falling back to decision_function.")
        y_scores = svm_binary.decision_function(X_test_scaled)  # Use decision scores as a fallback
    
    fpr, tpr, _ = roc_curve(y_test_binary, y_scores, pos_label=1)
    roc_auc = auc(fpr, tpr)
    
    # Plot ROC curve and save to static folder
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Binary SVM (Benign vs. Malignant)')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(os.path.join(ROOT_DIR, 'static', 'roc_curve_binary.png'))
    plt.close()
    
    return accuracy, f1, recall, roc_auc

# Step 3: Evaluate Subtype SVM (Placeholder)
def evaluate_subtype_svm(X_test, y_test_subtype):
    print("Subtype evaluation skipped due to lack of subtype labels in the dataset.")
    print("To enable subtype evaluation, use a dataset with ground truth subtype labels (e.g., SSM, NM, LMM, ALM).")
    return 0, 0, 0, {'SSM': 0, 'NM': 0, 'LMM': 0, 'ALM': 0}

# Step 4: Load Evaluation Metrics for Display
def load_metrics(train_dir, test_dir, benign_folder='benign', malignant_folder='malignant'):
    # Generate test set from the test folder
    X_test, y_test_binary, y_test_subtype = generate_test_set(
        test_dir, 
        benign_folder=benign_folder, 
        malignant_folder=malignant_folder
    )
    
    # Evaluate Binary SVM
    binary_accuracy, binary_f1, binary_recall, binary_auc = evaluate_binary_svm(X_test, y_test_binary)
    
    # Evaluate Subtype SVM (placeholder)
    subtype_accuracy, subtype_f1, subtype_recall, subtype_auc = evaluate_subtype_svm(X_test, y_test_subtype)
    
    return {
        'binary_accuracy': binary_accuracy,
        'binary_f1': binary_f1,
        'binary_recall': binary_recall,
        'binary_auc': binary_auc,
        'subtype_accuracy': subtype_accuracy,
        'subtype_f1': subtype_f1,
        'subtype_recall': subtype_recall,
        'subtype_auc': subtype_auc
    }

# Step 5: Hyperparameter Tuning and Cross-Validation
def tune_and_train_binary_svm(X_train, y_train):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Define parameter grid for tuning
    param_grid = {
        'C': [1, 5, 10, 50],
        'gamma': ['scale', 0.001, 0.01, 0.1],
    }
    
    # Base SVM model
    svm = SVC(kernel='rbf', class_weight='balanced', probability=True)
    
    # Grid search with 5-fold cross-validation
    grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
    grid_search.fit(X_train_scaled, y_train)
    
    # Best model
    best_svm = grid_search.best_estimator_
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation accuracy: {grid_search.best_score_:.3f}")
    
    # Save the best model and scaler
    joblib.dump(best_svm, os.path.join(ROOT_DIR, 'svm_binary_model.pkl'))
    joblib.dump(scaler, os.path.join(ROOT_DIR, 'scaler_binary.pkl'))
    print("Tuned Binary SVM model and scaler saved.")

# Main Function
def main():
    # Paths to dataset
    train_dir = os.path.join(ROOT_DIR, 'dataset', 'train')
    test_dir = os.path.join(ROOT_DIR, 'dataset', 'test')
    
    # Debug: Print directory paths
    print(f"Looking for training data in: {train_dir}")
    print(f"Looking for test data in: {test_dir}")
    
    # Specify folder names (update these if your dataset uses different names)
    benign_folder = 'benign'  # Change to 'non-malignant' if needed
    malignant_folder = 'malignant'  # Change to 'cancer' if needed
    
    # Load training data for tuning
    print("Loading training data for hyperparameter tuning...")
    X_train, y_train_binary, _, _ = load_dataset(train_dir, max_samples=8000, benign_folder=benign_folder, malignant_folder=malignant_folder)
    
    # Perform hyperparameter tuning and train the model
    print("Performing hyperparameter tuning with cross-validation...")
    tune_and_train_binary_svm(X_train, y_train_binary)
    
    # Load test data and evaluate
    metrics = load_metrics(
        train_dir, 
        test_dir, 
        benign_folder=benign_folder, 
        malignant_folder=malignant_folder
    )
    
    # Print metrics for Binary SVM
    print("\nEvaluating Binary SVM (Benign vs. Malignant) on Test Set:")
    print(f"Accuracy: {metrics['binary_accuracy']:.3f}")
    print(f"F1 Score: {metrics['binary_f1']:.3f}")
    print(f"Recall: {metrics['binary_recall']:.3f}")
    print(f"AUC: {metrics['binary_auc']:.3f}")
    print("ROC curve saved as 'static/roc_curve_binary.png'")
    
    # Print metrics for Subtype SVM (placeholder)
    print("\nEvaluating Subtype SVM (SSM, NM, LMM, ALM):")
    print(f"Accuracy: {metrics['subtype_accuracy']:.3f}")
    print(f"F1 Score (weighted): {metrics['subtype_f1']:.3f}")
    print(f"Recall (weighted): {metrics['subtype_recall']:.3f}")
    for cls in ['SSM', 'NM', 'LMM', 'ALM']:
        print(f"AUC for {cls}: {metrics['subtype_auc'][cls]:.3f}")
    print("ROC curves saved as 'static/roc_curve_subtype.png'")

if __name__ == "__main__":
    main()