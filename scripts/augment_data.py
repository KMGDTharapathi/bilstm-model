import pandas as pd
import os
import random
from collections import Counter

# --- Configuration ---
PROCESSED_DATA_DIR = "../data/processed_data"
INPUT_PATH = os.path.join(PROCESSED_DATA_DIR, "cleaned_dataset.csv") # Input is the individual keywords
OUTPUT_PATH = os.path.join(PROCESSED_DATA_DIR, "augmented_3class_dataset.csv") # New output file

# Templates for Sinhala Sentence Construction (Same as before)
TEMPLATES = [
    "ඒක ඇත්තටම {word}.", 
    "මට හරිම {word} දැනෙනවා.", 
    "ඒක {word} එකක්.", 
    "{word} කියලා කියන්න පුළුවන්.", 
    "මෙය ඉතා {word}.", 
    "නැවත {word} අත්දකින්න එපා.", 
    "ඔහු/ඇය {word} කෙනෙක්.", 
]

def map_to_3_classes(label):
    """Maps 6 fine-grained labels to 3 coarse-grained labels."""
    if label in ['joy', 'surprise']:
        return 'positive'
    elif label in ['sadness', 'fear', 'disgust']:
        return 'negative'
    elif label == 'anger':
        return 'anger' # Keeping anger separate as it's often distinct
    return 'unknown'

def augment_and_simplify(df, factor=3):
    """Generates synthetic sentences and maps to 3 classes."""
    new_data = []
    
    # 1. Map original labels
    df['label'] = df['label'].apply(map_to_3_classes)
    
    # 2. Add original keywords back
    new_data.extend(df.values.tolist()) 
    
    # 3. Augment by creating sentences
    print(f"Generating synthetic sentences (Factor: {factor}x)...")
    for _ in range(factor):
        for index, row in df.iterrows():
            word = row['clean_text'].strip()
            label = row['label']
            
            if len(word.split()) > 1 or not word:
                continue

            template = random.choice(TEMPLATES)
            sentence = template.replace("{word}", word)
            new_data.append([sentence, label])
            
    return pd.DataFrame(new_data, columns=['clean_text', 'label'])

if __name__ == "__main__":
    
    if not os.path.exists(INPUT_PATH):
        print(f"Error: Input data file not found at {INPUT_PATH}. Please run preprocess_dataset.py first.")
        exit()
        
    data = pd.read_csv(INPUT_PATH)
    data['clean_text'] = data['clean_text'].astype(str).str.strip()
    
    augmented_df = augment_and_simplify(data, factor=3)
    
    augmented_df = augmented_df[augmented_df['clean_text'].str.strip() != '']
    
    print(f"\n✅ Augmented and Simplified dataset saved: {len(augmented_df)} samples total.")
    print(f"New Class Distribution: {Counter(augmented_df['label'])}")

    augmented_df.to_csv(OUTPUT_PATH, index=False)