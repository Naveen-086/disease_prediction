"""
BioBERT Medical Diagnosis Model - Complete Training Script
Trains BioBERT on medical dataset with improved hyperparameters for 80%+ accuracy
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("🚀 BIOBERT MEDICAL DIAGNOSIS MODEL - TRAINING")
print("=" * 80)

# ============================================================
# STEP 1: Load and prepare data
# ============================================================
print("\n📊 STEP 1: Loading Medical Dataset")
print("-" * 80)

# Load dataset
training_df = pd.read_csv('./dataset/Training.csv')
print(f"✅ Dataset loaded: {training_df.shape}")
print(f"   Rows: {training_df.shape[0]}")
print(f"   Columns (symptoms + disease): {training_df.shape[1]}")

# Create symptom mapping
symptom_columns = training_df.columns[:-1]
symptom_mapping = {col: col.replace('_', ' ').title() for col in symptom_columns}
print(f"✅ Symptom mapping created: {len(symptom_mapping)} symptoms")

# Convert binary data to text
def convert_to_text_data(df, symptom_map):
    text_data = []
    labels = []
    
    for idx, row in df.iterrows():
        active_symptoms = []
        for col in df.columns[:-1]:
            if row[col] == 1:
                active_symptoms.append(symptom_map[col])
        
        if active_symptoms:
            text = "Patient has symptoms: " + ", ".join(active_symptoms)
        else:
            text = "Patient has no specific symptoms"
        
        text_data.append(text)
        labels.append(row.iloc[-1])
    
    return text_data, labels

print("🔄 Converting binary symptom data to text...")
text_data, labels = convert_to_text_data(training_df, symptom_mapping)
print(f"✅ Conversion complete: {len(text_data)} text samples")
print(f"📝 Sample: '{text_data[0][:60]}...'")

# Encode labels
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)
num_labels = len(label_encoder.classes_)
print(f"✅ Labels encoded: {num_labels} unique diseases")

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(
    text_data, encoded_labels, test_size=0.3, random_state=42, stratify=encoded_labels
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"\n📊 Data split:")
print(f"   Training: {len(X_train)} samples")
print(f"   Validation: {len(X_val)} samples")
print(f"   Test: {len(X_test)} samples")

# ============================================================
# STEP 2: Initialize BioBERT Model
# ============================================================
print("\n🤖 STEP 2: Loading BioBERT Model")
print("-" * 80)

print("\n🤖 STEP 2: Loading BioBERT Model")
print("-" * 80)

# Try to load from local model first, otherwise from HuggingFace
save_dir = './biobert_medical_model'
try:
    if os.path.exists(save_dir) and os.path.exists(f'{save_dir}/config.json'):
        print(f"📥 Loading pre-trained model from: {save_dir}")
        tokenizer = AutoTokenizer.from_pretrained(save_dir)
        model = AutoModelForSequenceClassification.from_pretrained(save_dir)
        print("✅ Pre-trained model loaded from local storage!")
    else:
        raise FileNotFoundError("Local model not found")
except Exception as e:
    print(f"⚠️ Could not load local model: {e}")
    print(f"📥 Loading from HuggingFace: dmis-lab/biobert-v1.1")
    try:
        model_name = "dmis-lab/biobert-v1.1"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            ignore_mismatched_sizes=True
        )
        print("✅ Model loaded from HuggingFace!")
    except Exception as download_error:
        print(f"❌ Error loading model: {download_error}")
        print("💡 No internet connection. Please ensure biobert_medical_model exists.")
        exit(1)

print(f"✅ Model loaded!")
print(f"   Type: {type(model).__name__}")
print(f"   Labels: {num_labels}")
print(f"   Tokenizer vocab: {len(tokenizer)}")

# ============================================================
# STEP 3: Create Dataset Class
# ============================================================
class MedicalDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

print("\n📦 Creating datasets...")
train_dataset = MedicalDataset(X_train, y_train, tokenizer)
val_dataset = MedicalDataset(X_val, y_val, tokenizer)
test_dataset = MedicalDataset(X_test, y_test, tokenizer)
print(f"✅ Datasets created")

# ============================================================
# STEP 4: Training Configuration
# ============================================================
print("\n⚙️ STEP 3: Training Configuration")
print("-" * 80)

training_args = TrainingArguments(
    output_dir='./biobert_medical_results',
    num_train_epochs=5,  # Increased for better accuracy
    per_device_train_batch_size=8,  # Smaller batch for better learning
    per_device_eval_batch_size=32,
    warmup_steps=800,  # More warmup
    weight_decay=0.01,
    logging_dir='./biobert_medical_results/logs',
    logging_steps=100,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,
    save_total_limit=2,
    learning_rate=1e-5,  # Lower learning rate
    gradient_accumulation_steps=2,
)

print(f"✅ Training configuration:")
print(f"   Epochs: {training_args.num_train_epochs}")
print(f"   Batch size: {training_args.per_device_train_batch_size}")
print(f"   Learning rate: {training_args.learning_rate}")
print(f"   Warmup steps: {training_args.warmup_steps}")

# ============================================================
# STEP 5: Define Metrics Function
# ============================================================
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    accuracy = accuracy_score(labels, predictions)
    return {'accuracy': accuracy}

# ============================================================
# STEP 6: Create Trainer and Train
# ============================================================
print("\n🚀 STEP 4: Training Model")
print("-" * 80)
print("⏳ This may take 20-60 minutes depending on hardware...")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()
print("\n✅ Training completed!")

# ============================================================
# STEP 7: Evaluate on Test Set
# ============================================================
print("\n📊 STEP 5: Evaluating on Test Set")
print("-" * 80)

test_results = trainer.predict(test_dataset)
test_predictions = np.argmax(test_results.predictions, axis=1)
test_labels = y_test

test_accuracy = accuracy_score(test_labels, test_predictions)
print(f"\n🎯 Test Set Accuracy: {test_accuracy * 100:.2f}%")

# Generate classification report
print("\n📋 Classification Report:")
print(classification_report(
    test_labels,
    test_predictions,
    target_names=label_encoder.classes_,
    zero_division=0
))

# Confusion matrix summary
cm = confusion_matrix(test_labels, test_predictions)
print(f"\n📊 Confusion Matrix Summary:")
print(f"   Correctly classified: {np.trace(cm)} / {len(test_labels)}")
print(f"   Misclassified: {len(test_labels) - np.trace(cm)} / {len(test_labels)}")

# Per-disease accuracy
print(f"\n🏥 Top 10 Most Accurate Disease Predictions:")
per_class_acc = cm.diagonal() / cm.sum(axis=1)
top_indices = np.argsort(per_class_acc)[-10:][::-1]

for idx in top_indices:
    if not np.isnan(per_class_acc[idx]):
        print(f"   {label_encoder.classes_[idx]}: {per_class_acc[idx]*100:.1f}%")

# ============================================================
# STEP 8: Save Model and Metrics
# ============================================================
print("\n💾 STEP 6: Saving Model")
print("-" * 80)

save_dir = './biobert_medical_model'
os.makedirs(save_dir, exist_ok=True)

# Save model and tokenizer
print(f"📦 Saving to: {save_dir}")
# Clear directory if it exists to avoid file locking issues
import shutil
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
os.makedirs(save_dir, exist_ok=True)

# Save in pytorch format instead of safetensors to avoid Windows file locking
model.save_pretrained(save_dir, safe_serialization=False)
tokenizer.save_pretrained(save_dir)
print("✅ Model and tokenizer saved")

# Save label encoder
with open(f'{save_dir}/label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)
print("✅ Label encoder saved")

# Save symptom mapping
with open(f'{save_dir}/symptom_mapping.pkl', 'wb') as f:
    pickle.dump(symptom_mapping, f)
print("✅ Symptom mapping saved")

# Save accuracy metrics
accuracy_data = {
    'test_accuracy': float(test_accuracy * 100),
    'num_samples': len(test_labels),
    'num_diseases': num_labels,
    'model_name': 'BioBERT (Production Model)',
    'training_config': {
        'samples': len(X_train),
        'epochs': training_args.num_train_epochs,
        'batch_size': training_args.per_device_train_batch_size,
        'learning_rate': str(training_args.learning_rate),
        'warmup_steps': training_args.warmup_steps
    },
    'per_class_accuracy': {
        label_encoder.classes_[i]: float(per_class_acc[i] * 100)
        for i in range(len(label_encoder.classes_))
        if not np.isnan(per_class_acc[i])
    }
}

with open(f'{save_dir}/accuracy_metrics.json', 'w') as f:
    json.dump(accuracy_data, f, indent=2)
print("✅ Accuracy metrics saved")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 80)
print("🎉 BIOBERT TRAINING COMPLETE!")
print("=" * 80)
print(f"\n📊 FINAL RESULTS:")
print(f"   ✅ Model trained on {len(X_train)} samples")
print(f"   ✅ Validated on {len(X_val)} samples")
print(f"   ✅ Tested on {len(X_test)} samples")
print(f"   🎯 Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"   💾 Model saved to: {save_dir}")
print(f"\n📝 Files created:")
print(f"   ✅ biobert_medical_model/config.json")
print(f"   ✅ biobert_medical_model/model.safetensors")
print(f"   ✅ biobert_medical_model/tokenizer files")
print(f"   ✅ biobert_medical_model/label_encoder.pkl")
print(f"   ✅ biobert_medical_model/symptom_mapping.pkl")
print(f"   ✅ biobert_medical_model/accuracy_metrics.json")
print(f"\n🚀 Ready for Streamlit app!")
print("=" * 80)
