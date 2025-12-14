import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.utils import class_weight
from tensorflow.keras.utils import to_categorical
from collections import Counter

# --- Configuration & Paths ---
PROCESSED_DATA_DIR = "../data/processed_data"
MODEL_DIR = "../models"
os.makedirs(MODEL_DIR, exist_ok=True)

# CRITICAL: Using the new 3-class augmented data file
DATA_PATH = os.path.join(PROCESSED_DATA_DIR, "augmented_3class_dataset.csv") 
MODEL_PATH = os.path.join(MODEL_DIR, "sinhala_3class_bilstm_model.h5") 

# --- Hyperparameters ---
MAX_SEQUENCE_LENGTH = 50 
MAX_WORDS = 10000        
EMBEDDING_DIM = 200      
TEST_SIZE = 0.2
RANDOM_STATE = 42
EPOCHS = 30              
BATCH_SIZE = 32

# ---------------------------------------------
# STEP 1: Load and Prepare Data
# ---------------------------------------------
print("--- Loading and Preparing Data ---")
try:
    data = pd.read_csv(DATA_PATH)
    data['label'] = data['label'].astype(str).str.lower()
    data = data.dropna(subset=['clean_text', 'label'])
except FileNotFoundError:
    print(f"Error: Data file not found at {DATA_PATH}. Please run augment_data.py first.")
    exit()

# Filter out empty clean_text entries
data = data[data['clean_text'].str.strip() != '']

# 1. Encode Labels
le = LabelEncoder()
y_encoded = le.fit_transform(data['label'])
NUM_CLASSES = len(le.classes_)
y_categorical = to_categorical(y_encoded)

print(f"Total samples for training/testing: {len(data)}")
print(f"Classes: {NUM_CLASSES} ({le.classes_})")
print(f"Class Distribution: {Counter(data['label'])}")

# 2. Tokenization and Padding
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<unk>")
tokenizer.fit_on_texts(data['clean_text'])

X_sequences = tokenizer.texts_to_sequences(data['clean_text'])
X_padded = pad_sequences(X_sequences, maxlen=MAX_SEQUENCE_LENGTH)

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X_padded, y_categorical, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
)

# 4. Save Test Data for Evaluation Script (FIXED: Saves .npy files)
print("Saving test data (X_test, y_test) for evaluation...")
X_TEST_PATH = os.path.join(MODEL_DIR, "X_test.npy")
Y_TEST_PATH = os.path.join(MODEL_DIR, "y_test.npy")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.npy")

np.save(X_TEST_PATH, X_test)
np.save(Y_TEST_PATH, y_test)
np.save(CLASS_NAMES_PATH, le.classes_)
print(f"Test data saved to {MODEL_DIR}")

# 5. Calculate Class Weights (Essential to fight mode collapse/bias)
y_integers = np.argmax(y_train, axis=1)
class_weights_array = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_integers),
    y=y_integers
)
class_weights = dict(enumerate(class_weights_array))

# ---------------------------------------------
# STEP 2: Define Model (Simplified BiLSTM, NO Conv1D)
# ---------------------------------------------
print("\n--- Defining Model Architecture (Simplified BiLSTM) ---")
VOCAB_SIZE = len(tokenizer.word_index) + 1

model = Sequential()

# Standard Embedding Layer (Learns Sinhala from scratch)
model.add(Embedding(
    input_dim=VOCAB_SIZE, 
    output_dim=EMBEDDING_DIM, 
    input_length=MAX_SEQUENCE_LENGTH,
))

# Added more aggressive Dropout at the embedding output
model.add(Dropout(0.5))

# Simplified: Removed Conv1D layer
model.add(Bidirectional(LSTM(64, dropout=0.5, recurrent_dropout=0.5)))
model.add(Dense(NUM_CLASSES, activation='softmax'))

# ---------------------------------------------
# STEP 3: Compile and Train
# ---------------------------------------------
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True), 
    ModelCheckpoint(filepath=MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
]

print("\nStarting Training on 3-Class Sinhala Augmented Data...")

history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
    class_weight=class_weights, 
    verbose=1
)

print(f"\n✅ Training complete. Best model saved to {MODEL_PATH}")
final_val_acc = max(history.history['val_accuracy'])
print(f"Final Validation Accuracy: {final_val_acc:.4f}")