import os
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuration & Paths ---
MODEL_DIR = "../models"
MODEL_PATH = os.path.join(MODEL_DIR, "sinhala_3class_bilstm_model.h5")

# Paths to the test data and class names (saved by train_bilstm_model.py)
X_TEST_PATH = os.path.join(MODEL_DIR, "X_test.npy")
Y_TEST_PATH = os.path.join(MODEL_DIR, "y_test.npy")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.npy") # The fixed path

# ---------------------------------------------
# STEP 1: Load Model and Data
# ---------------------------------------------
print("--- Loading Model and Test Data ---")
try:
    # Load the trained model
    model = load_model(MODEL_PATH)
    
    # Load test data and true labels
    X_test = np.load(X_TEST_PATH)
    y_test = np.load(Y_TEST_PATH)
    
    # Load Class Names (FIX: Using .npy instead of .pickle)
    CLASS_NAMES_RAW = np.load(CLASS_NAMES_PATH, allow_pickle=True)
    
    # Ensure CLASS_NAMES is a list of strings
    if len(CLASS_NAMES_RAW.shape) == 0:
        CLASS_NAMES = [str(CLASS_NAMES_RAW.item())]
    else:
        CLASS_NAMES = [str(c) for c in CLASS_NAMES_RAW]

except FileNotFoundError as e:
    print(f"Error: Required file not found. Have you run 'train_bilstm_model.py' first?")
    print(f"Missing file: {e.filename}")
    exit()

print(f"Test features loaded: {X_test.shape}")
print(f"Test labels loaded: {y_test.shape}")
print(f"Class Names found: {CLASS_NAMES}")
NUM_CLASSES = len(CLASS_NAMES)


# ---------------------------------------------
# STEP 2: Evaluation
# ---------------------------------------------
print("\n--- Model Evaluation ---")
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ Test Set Accuracy: {accuracy*100:.2f}%")
print(f"📉 Test Set Loss: {loss:.4f}")

# ---------------------------------------------
# STEP 3: Detailed Metrics and Confusion Matrix
# ---------------------------------------------
# Predict classes
y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# Classification Report
print("\n--- Classification Report (Detailed Metrics) ---")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
print("\n--- Confusion Matrix ---")
print(cm)

# Optional: Plot Confusion Matrix for better visualization
if plt and sns:
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix (3-Class Sinhala)')
    plt.show()