# College Review Demo Guide
## AI Medical Diagnosis System with Federated Learning

---

## Quick Start

**Double-click `start_demo.ps1`** (or right-click → Run with PowerShell)

This opens two browser tabs automatically:
- **http://localhost:8501** → Disease Prediction App
- **http://localhost:8502** → Federated Learning Dashboard

---

## What to Show in App 1 – Disease Prediction (port 8501)

### Step 1: Live Disease Prediction Demo

1. Go to **"Disease Prediction"** page in the sidebar
2. Select **4–6 symptoms** from the multi-select dropdown (e.g., headache, fever, nausea, vomiting)  
3. Choose a model:
   - **Random Forest** – fast, tree-based ensemble
   - **SVM** – support vector classification
   - **Gradient Boosting** – best traditional ML
   - **BioBERT** *(if loaded)* – medical NLP transformer
4. Click **"Predict Disease"**
5. Show the reviewers:
   - Predicted disease name + confidence %
   - Top 3 alternative diagnoses
   - Disease description, precautions, diet, workout advice

### Step 2: Model Performance Comparison

1. Go to **"Model Performance"** page
2. Shows accuracy comparison chart for all 5+ models
3. Highlight that **BioBERT achieves 89.38%** – highest accuracy

### Step 3: Disease Database

1. Go to **"Disease Database"** page
2. Search for any disease to show the knowledge base

---

## What to Show in App 2 – Federated Learning Dashboard (port 8502)

### How Federated Learning Works

```
Normal ML:                         Federated Learning:
                                   
Patient Data → Central Server     Patient Data → Stays at Hospital!
     ↕                                 ↕
  All data                        Only model weights (updates) shared
  exposed!                              ↕
                                   Central Server aggregates weights
                                        ↕
                                   Better global model, zero data sharing
```

### Demo Steps

1. Go to **"Federated Learning"** page
2. Configure:
   - **Hospitals**: 3–5
   - **Rounds**: 3–5  
   - **Model**: RandomForest or GradientBoosting
3. Click **"Start Federated Learning"**
4. Show the animations of each hospital training locally and only sharing model weights
5. Show the **accuracy improvement chart** across rounds

### FL Disease Prediction Demo

1. On the **Federated Learning** page, scroll down to the prediction section
2. Enter symptoms as comma-separated text (e.g., `fever, headache, nausea`)
3. Choose the FL model (RandomForest recommended)
4. Click **"Predict with Federated Model"**
5. This shows how multiple hospital models vote and the server aggregates

---

## Key Talking Points for Reviewers

### System Architecture
- **6 ML Models**: SVM, Random Forest, XGBoost, Gradient Boosting, Naive Bayes, Neural Network
- **1 Transformer Model**: BioBERT (fine-tuned on medical data)
- **Federated Learning**: Simulates 3–5 hospitals collaborating without sharing data
- **Dataset**: 4,920+ samples, 133 symptoms, 41 diseases

### Federated Learning Privacy Benefits
| Traditional ML | Federated Learning |
|---|---|
| All patient data sent to server | Patient data NEVER leaves the hospital |
| Single point of failure | Distributed across hospitals |
| HIPAA/GDPR risk | Privacy-compliant by design |
| One large dataset | Multiple local datasets |

### Accuracy Results
| Model | Test Accuracy |
|---|---|
| BioBERT (Transformer) | **89.38%** |
| Fast Deep Neural Network | 77.40% |
| XGBoost | 67.77% |
| Random Forest | 67.60% |
| SVM | 64.79% |
| Naive Bayes | 21.30% |
| Federated Learning (RF) | ~65-70% |

### Why Federated Learning Matters
1. **Privacy**: Patient records stay at the hospital
2. **Scale**: Learn from more data without centralizing it
3. **Legal compliance**: Meets HIPAA, GDPR requirements
4. **Robustness**: No single point of failure

---

## Troubleshooting

| Problem | Solution |
|---|---|
| App won't start | Run `pip install streamlit` in the venv |
| BioBERT not loaded | Normal – runs fine with sklearn models only |
| "Model not found" | Ignore – models train automatically on first run |
| Port already in use | Change `--server.port 8503` in the command |

---

## Manual Start (if launcher fails)

```powershell
# Terminal 1 – Disease Prediction App
cd d:\ml_models_final_year_project\backend
..\.venv\Scripts\streamlit.exe run app.py --server.port 8501

# Terminal 2 – Federated Learning Dashboard
cd d:\ml_models_final_year_project\backend\FL
..\..\.venv\Scripts\streamlit.exe run fl_dashboard.py --server.port 8502
```
