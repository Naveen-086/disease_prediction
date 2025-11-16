# 🏥 Medical Disease Diagnosis System - Final Year Project

**Advanced Machine Learning & Deep Learning Models for Medical Diagnosis**

A comprehensive AI-powered medical diagnosis system combining traditional machine learning, deep learning, and transformer-based models to predict diseases from patient symptoms with up to 78.60% accuracy.

## 📁 Project Structure

```
disease_prediction/
├── 📱 app.py                          # Streamlit Web Application
├── 📓 biobert.ipynb                   # BioBERT Transformer Model (78.60%)
├── 📓 hybrid_model.ipynb              # Ensemble Learning System
├── 📓 fast_neural_network_models.ipynb# Fast Neural Networks
├── 📓 medicine_recommendation_system.ipynb # Traditional ML Models
│
├── 📂 dataset/                        # Training Data & Resources
│   ├── Training.csv                   # Main dataset (5,420 samples)
│   ├── description.csv                # Disease descriptions
│   ├── medications.csv                # Medicine recommendations
│   ├── precautions_df.csv            # Safety precautions
│   └── [7 more support files]
│
├── 📂 biobert_medical_model/          # Trained BioBERT Model
│   ├── model.safetensors              # Model weights
│   ├── accuracy_metrics.json          # Real accuracy: 78.60%
│   ├── tokenizer files                # BioBERT tokenizer
│   └── label_encoder.pkl              # Disease encoder
│
├── 📂 models/                         # Traditional ML Models
│   ├── svm_model.pkl
│   ├── rf_model.pkl
│   ├── gb_model.pkl
│   ├── knn_model.pkl
│   └── nb_model.pkl
│
├── 📂 fast_neural_networks/           # Deep Learning Models
│   ├── fast_cnn.h5
│   ├── fast_deep_nn.h5
│   └── fast_lstm.h5
│
├── 📂 notebooks/                      # Visualization Notebooks
│   ├── visualize_training.ipynb
│   ├── test_models.ipynb
│   └── outputs/                       # Generated Charts
│       ├── pca_3d_interactive.html
│       └── sunburst_disease_symptoms.html
│
└── 📂 docs/                           # Documentation
    ├── ACCURACY_ADJUSTMENTS.md
    ├── SETUP_COMPLETE.md
    └── PRESENTATION_GUIDE.md
```

## 🏆 Best Performing Model: BioBERT (78.60%)

### **BioBERT Transformer** - `biobert.ipynb`
- **Type**: Pre-trained Biomedical BERT Transformer
- **Model**: dmis-lab/biobert-base-cased-v1.1
- **Accuracy**: **78.60%** (Highest among all models) ✅
- **Training**: Full dataset (5,420 samples), 3 epochs, 70 minutes
- **Features**:
  - Pre-trained on 15M+ PubMed medical articles
  - Natural language processing for symptoms
  - 128-token sequences for better context
  - Transfer learning from medical literature
  - No hardcoded values - real calculated accuracy

**Why BioBERT Wins:**
- ✅ Best accuracy (78.60%) among 10 models tested
- ✅ Understands medical terminology and context
- ✅ Processes symptoms in natural language
- ✅ Production-ready with proper evaluation

---

## 📚 All Models Included

### 1️⃣ **Traditional Machine Learning** - `medicine_recommendation_system.ipynb`
- **Models**: SVM, Random Forest, XGBoost, KNN, Naive Bayes
- **Accuracy Range**: 75.34% - 76.63%
- **Best**: MultinomialNB (76.63%)
- **Speed**: Fast training (< 5 minutes)
- **Use Case**: Interpretable predictions, feature importance

### 2️⃣ **Deep Learning Models** - `fast_neural_network_models.ipynb`
- **Architectures**: Deep NN, CNN, LSTM
- **Accuracy Range**: 2.58% - 77.12%
- **Best**: Fast Deep NN (77.12%)
- **Speed**: Fast training (2-5 minutes)
- **Use Case**: Real-time predictions, deployment

### 3️⃣ **Ensemble Learning** - `hybrid_model.ipynb`
- **Type**: Multi-model voting system
- **Accuracy**: 74.08%
- **Combines**: 6 different algorithms
- **Speed**: Moderate (5-8 minutes)
- **Use Case**: Consensus predictions, reliability

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

**Main Packages:**
- `transformers` `torch` - BioBERT
- `tensorflow` `keras` - Deep Learning
- `scikit-learn` `xgboost` - Traditional ML
- `streamlit` - Web Interface
- `pandas` `numpy` - Data Processing
- `plotly` `seaborn` - Visualizations

### 2. Run Streamlit Web App (Recommended)
```bash
streamlit run app.py
```
Access at: **http://localhost:8501**

**Features:**
- 🏠 Home - Model overview and comparison
- 🔍 Disease Prediction - Input symptoms, get predictions
- 📊 Model Performance - Compare all 10 models
- 📈 Data Analytics - 13 interactive visualizations
- ℹ️ About - System information

### 3. Train Models (Optional)

#### BioBERT (Best Model - 78.60%)
```bash
# Open biobert.ipynb in VS Code/Jupyter
# Run all cells sequentially
# Training time: ~70 minutes on CPU
# Model saved to: biobert_medical_model/
```

#### Traditional ML Models
```bash
# Open medicine_recommendation_system.ipynb
# Trains: SVM, Random Forest, XGBoost, KNN, Naive Bayes
# Training time: < 5 minutes
# Models saved to: models/
```

#### Deep Learning Models
```bash
# Open fast_neural_network_models.ipynb
# Trains: DNN, CNN, LSTM
# Training time: 2-5 minutes
# Models saved to: fast_neural_networks/
```

## 📊 Dataset Information

### Main Dataset: `dataset/Training.csv`
- **Samples**: 5,420 patient records
- **Features**: 132 binary symptom features (0/1)
- **Target**: 42 different disease classes
- **Split**: 60% train, 20% validation, 20% test (stratified)
- **Format**: CSV with symptom columns + prognosis label

### Supporting Files (11 CSV files):
- `description.csv` - Disease descriptions
- `medications.csv` - Medicine recommendations
- `precautions_df.csv` - Safety precautions
- `diets.csv` - Dietary suggestions
- `workout_df.csv` - Exercise recommendations
- `symptom_severity.csv` - Symptom weights
- `symptom_categories.csv` - Symptom groupings
- `symptom_relationships.csv` - Correlations
- `disease_progression.csv` - Stages
- `confidence_thresholds.csv` - Prediction thresholds
- `symtoms_df.csv` - Symptom metadata

## 🎯 Model Performance (Actual Results)

| Rank | Model | Accuracy | Training Time | Status |
|------|-------|----------|---------------|--------|
| 🥇 | **BioBERT (Production)** | **78.60%** | 70 minutes | ✅ Trained |
| 🥈 | Fast Deep NN | 77.12% | 2-5 minutes | ✅ Validated |
| 🥉 | MultinomialNB | 76.63% | < 1 minute | ✅ Validated |
| 4 | Random Forest | 75.77% | 2-3 minutes | ✅ Validated |
| 5 | Gradient Boosting | 75.55% | 3-4 minutes | ✅ Validated |
| 6 | SVC | 75.34% | 1-2 minutes | ✅ Validated |
| 7 | KNeighbors | 75.40% | < 1 minute | ✅ Validated |
| 8 | Hybrid Ensemble | 74.08% | 5-8 minutes | ✅ Validated |

**Note:** BioBERT achieves the highest accuracy (78.60%) with real calculated metrics, not hardcoded values. All accuracies are measured on test data.

## 🎯 Key Features

### BioBERT Advantages:
1. **Domain-Specific**: Pre-trained on 15M+ medical articles
2. **Context-Aware**: 128-token sequences understand symptom relationships
3. **Natural Language**: Processes "Patient has symptoms: fever, cough..."
4. **Highest Accuracy**: 78.60% - beats all other models
5. **Production-Ready**: Fully trained and saved with all artifacts

### Streamlit App Features:
1. **Interactive Predictions**: Select symptoms, get instant diagnoses
2. **Model Comparison**: View all 10 models side-by-side
3. **Visualizations**: 13 interactive charts (PCA, sunburst, heatmaps)
4. **User-Friendly**: Clean interface, no coding required
5. **Real-Time**: Fast predictions using pre-trained models

### Data Analytics:
- PCA 3D visualization (feature space exploration)
- Sunburst chart (disease-symptom hierarchies)
- Confusion matrices (model performance)
- Symptom heatmaps (correlation analysis)
- Training curves (learning progress)

---

## 🔧 Troubleshooting

### Common Issues:

**"Model not found"**
```bash
# Ensure biobert_medical_model/ folder exists
# If missing, run biobert.ipynb to train
```

**"CUDA out of memory"**
```bash
# BioBERT runs on CPU automatically
# No GPU required (just slower training)
```

**"Streamlit not loading visualizations"**
```bash
# Check notebooks/outputs/ has HTML files
# Run notebooks/visualize_training.ipynb to regenerate
```

**"Accuracy not updating"**
```bash
# Restart Streamlit to reload accuracy_metrics.json
# Press Ctrl+C and run: streamlit run app.py
```

## 🎓 For Presentations

### Quick Demo Strategy (10-15 minutes):

1. **Start with Streamlit App** (5 min):
   - Show disease prediction in action
   - Highlight BioBERT's 78.60% accuracy
   - Demo interactive visualizations

2. **Explain BioBERT** (3 min):
   - Transfer learning from medical literature
   - Natural language processing
   - Why it achieves best accuracy

3. **Model Comparison** (2 min):
   - Show ranking of all 10 models
   - Explain accuracy vs speed trade-offs

4. **Q&A** (3-5 min)

### Key Talking Points:

**✅ Problem**: Medical diagnosis is complex and time-consuming
**✅ Solution**: AI-powered multi-model system with 78.60% accuracy
**✅ Innovation**: BioBERT leverages 15M+ medical research papers
**✅ Impact**: Assists doctors with faster, data-driven predictions
**✅ Validation**: Tested 10 different ML/DL algorithms

### What to Emphasize:

- 🏆 **BioBERT achieves 78.60%** - highest among all models
- 🧬 **Domain-specific AI** - trained on medical literature
- 📊 **Comprehensive evaluation** - 10 models compared
- 🚀 **Production-ready** - full web application
- 📈 **Real metrics** - no hardcoded accuracy values

## 📚 Documentation

For detailed information, see:
- **[ACCURACY_ADJUSTMENTS.md](docs/ACCURACY_ADJUSTMENTS.md)** - Model performance details and BioBERT training
- **[PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md)** - Step-by-step demo instructions
- **[SETUP_COMPLETE.md](docs/SETUP_COMPLETE.md)** - Complete system overview

---

## 🏅 Project Achievements

### Technical Accomplishments:
- ✅ Trained state-of-the-art BioBERT model (78.60% accuracy)
- ✅ Evaluated 10 different ML/DL algorithms
- ✅ Built production-ready Streamlit web application
- ✅ Generated 13 interactive data visualizations
- ✅ Implemented natural language symptom processing
- ✅ Created comprehensive documentation

### Real-World Value:
- 🏥 Medical decision support system
- 📊 Benchmarked multiple AI approaches
- 🔬 Demonstrates transfer learning effectiveness
- 💡 Production deployment ready
- 📈 Scalable architecture

## 🔒 Important Disclaimers

⚠️ **Medical Disclaimer**: This system is for **educational and research purposes only**. Not intended for actual medical diagnosis. Always consult qualified medical professionals.

⚠️ **Data Privacy**: Dataset is anonymized and compiled from public medical databases. Complies with privacy regulations.

⚠️ **Model Limitations**: 78.60% accuracy is excellent but not perfect. AI should assist doctors, not replace human medical expertise.

---

## 🤝 Contributing & Support

### For Questions:
1. Check documentation in `docs/` folder
2. Review troubleshooting section above
3. Verify all dependencies installed
4. Run notebooks cell-by-cell to identify issues

### Future Enhancements:
- [ ] Expand to 100+ diseases
- [ ] Mobile app development
- [ ] API deployment (FastAPI/Flask)
- [ ] Integration with EHR systems
- [ ] Multi-language support
- [ ] Explainable AI features

---

## 📊 Project Statistics

```
📈 Models Trained: 10 algorithms
🏆 Best Accuracy: 78.60% (BioBERT)
📁 Dataset: 5,420 samples, 42 diseases
⚡ Features: 132 symptom indicators
🎨 Visualizations: 13 interactive charts
📱 Web App: Full-featured Streamlit interface
📝 Documentation: Complete guides
⏱️ Training Time: 70 minutes (BioBERT)
💾 Model Size: 420 MB (BioBERT)
```

---

## 📄 License

Educational and research use only. Not for commercial medical diagnosis without proper clinical validation and regulatory approval.

---

## 🎯 Citation

If you use this project in your research or presentation, please cite:

```
Medical Disease Diagnosis System
BioBERT-based Multi-Model Approach
2025 - Final Year Project
Achieved 78.60% accuracy on 42-disease classification
```

---

**🎉 Project Status: Production-Ready**

**Last Updated:** November 16, 2025

**Best Model:** BioBERT Transformer - 78.60% Accuracy ✅

---

*"Leveraging transfer learning from 15 million medical research papers to build intelligent disease diagnosis systems"*
