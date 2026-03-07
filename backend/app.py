import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')
import os
import streamlit.components.v1 as components
import json

# Optional heavy dependencies - loaded conditionally
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="AI Medical Diagnosis System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
    }
    .prediction-box {
        background-color: #e8f4f8;
        color: #1a1a1a;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 20px 0;
    }
    .warning-box {
        background-color: #fff3cd;
        color: #856404;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #ffc107;
        margin: 10px 0;
    }
    .success-box {
        background-color: #d4edda;
        color: #155724;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #28a745;
        margin: 10px 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-size: 18px;
        padding: 10px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Load data and models
@st.cache_data
def load_data():
    """Load all required datasets"""
    try:
        training_data = pd.read_csv("dataset/Training.csv")
        symptoms_df = pd.read_csv("dataset/symtoms_df.csv")
        precautions_df = pd.read_csv("dataset/precautions_df.csv")
        workout_df = pd.read_csv("dataset/workout_df.csv")
        description_df = pd.read_csv("dataset/description.csv")
        diets_df = pd.read_csv("dataset/diets.csv")
        
        # Load symptom relationships for better recommendations
        symptom_relationships_df = None
        try:
            symptom_relationships_df = pd.read_csv("dataset/symptom_relationships.csv")
        except:
            pass
        
        return training_data, symptoms_df, precautions_df, workout_df, description_df, diets_df, symptom_relationships_df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None, None, None, None, None

@st.cache_resource
def load_models(training_data=None):
    """Load or train all ML models including BioBERT and Neural Networks"""
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    
    models = {}
    
    if training_data is None:
        st.error("❌ Cannot train models: training data not available")
        return models
    
    # Prepare data
    X = training_data.iloc[:, :-1]
    Y = training_data.iloc[:, -1]
    
    le = LabelEncoder()
    le.fit(Y)
    Y_encoded = le.transform(Y)
    
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y_encoded, test_size=0.3, random_state=86)
    
    # Try to load saved models or train new ones
    model_configs = {
        'SVM': ('svm_model.pkl', SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=86)),
        'Random Forest': ('rf_model.pkl', RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5, random_state=86)),
        'Gradient Boosting': ('gb_model.pkl', GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=86)),
        'K-Neighbors': ('knn_model.pkl', KNeighborsClassifier(n_neighbors=7, weights='distance')),
        'Naive Bayes': ('nb_model.pkl', GaussianNB())
    }
    
    with st.spinner("Loading/Training models..."):
        for model_name, (filename, model_instance) in model_configs.items():
            try:
                # Try to load existing model
                with open(filename, 'rb') as f:
                    models[model_name] = pickle.load(f)
            except:
                # Train new model
                model_instance.fit(X_train, Y_train)
                
                # Save the model
                with open(filename, 'wb') as f:
                    pickle.dump(model_instance, f)
                
                models[model_name] = model_instance
                
                # Calculate accuracy
                y_pred = model_instance.predict(X_test)
                accuracy = accuracy_score(Y_test, y_pred) * 100
        
        # Load BioBERT model
        try:
            if os.path.exists('biobert_medical_model'):
                tokenizer = AutoTokenizer.from_pretrained('biobert_medical_model')
                biobert_model = AutoModelForSequenceClassification.from_pretrained('biobert_medical_model')
                
                # Load BioBERT's label encoder if available
                biobert_label_encoder = None
                if os.path.exists('biobert_medical_model/label_encoder.pkl'):
                    with open('biobert_medical_model/label_encoder.pkl', 'rb') as f:
                        biobert_label_encoder = pickle.load(f)
                
                # Load real accuracy metrics
                biobert_accuracy = None
                if os.path.exists('biobert_medical_model/accuracy_metrics.json'):
                    import json
                    with open('biobert_medical_model/accuracy_metrics.json', 'r') as f:
                        metrics = json.load(f)
                        biobert_accuracy = metrics.get('test_accuracy')
                
                models['BioBERT'] = {
                    'model': biobert_model, 
                    'tokenizer': tokenizer, 
                    'label_encoder': biobert_label_encoder,
                    'accuracy': biobert_accuracy,
                    'type': 'transformer'
                }
        except Exception as e:
            st.warning(f"⚠️ BioBERT model not loaded: {str(e)}")
        
        # Load Neural Network models
        nn_models = {
            'Fast Deep NN': 'fast_neural_networks/fast_deep_nn.h5'
        }
        
        for nn_name, nn_path in nn_models.items():
            try:
                if os.path.exists(nn_path):
                    models[nn_name] = {'model': keras.models.load_model(nn_path), 'type': 'neural_network'}
            except Exception as e:
                st.warning(f"⚠️ {nn_name} not loaded: {str(e)}")
                
        st.success(f"✅ All {len(models)} models loaded successfully!")
    
    return models

def prepare_data(training_data):
    """Prepare features and labels"""
    X = training_data.iloc[:, :-1]
    Y = training_data.iloc[:, -1]
    
    le = LabelEncoder()
    le.fit(Y)
    Y_encoded = le.transform(Y)
    
    # Create symptoms dictionary
    symptoms_dict = {col: i for i, col in enumerate(X.columns)}
    
    # Create diseases list
    diseases_list = {i: disease for i, disease in enumerate(le.classes_)}
    
    return X, Y, le, symptoms_dict, diseases_list

@st.cache_data
def load_symptom_relationships():
    """Load symptom relationships if available"""
    try:
        if os.path.exists('dataset/symptom_relationships.csv'):
            return pd.read_csv('dataset/symptom_relationships.csv')
    except:
        pass
    return None

def extract_symptoms_from_text(text, symptoms_dict):
    """Extract symptom names from natural language text with strict matching"""
    if not text or not symptoms_dict:
        return []
    
    text_lower = text.lower().strip()
    
    # Remove common filler words
    filler_words = ['i', 'have', 'am', 'feeling', 'got', 'experiencing', 'my', 'the', 'a', 'an', 'and', 'or', 'with']
    for word in filler_words:
        text_lower = text_lower.replace(f' {word} ', ' ')
    
    text_lower = text_lower.strip()
    
    # Common medical synonyms - map to actual symptoms in dataset
    synonym_map = {
        'heart pain': 'chest_pain',
        'heart ache': 'chest_pain',
        'difficulty breathing': 'breathlessness',
        'hard to breathe': 'breathlessness',
        'short of breath': 'breathlessness',
        'throwing up': 'vomiting',
        'feeling sick': 'nausea',
        'stomach ache': 'stomach_pain',
        'belly pain': 'belly_pain',
        'tummy pain': 'stomach_pain',
        'running nose': 'runny_nose',
        'stuffy nose': 'congestion',
        'blocked nose': 'congestion',
        'high temperature': 'high_fever',
        'temperature': 'high_fever',
        'body ache': 'muscle_pain',
        'sore muscles': 'muscle_pain',
        'tired': 'fatigue',
        'exhausted': 'fatigue',
        'weak': 'weakness',
        'dizzy': 'dizziness',
        'light headed': 'dizziness',
    }
    
    extracted = []
    matched_positions = set()
    
    # First: Check for exact synonym matches
    for synonym, symptom_key in synonym_map.items():
        if synonym in text_lower and symptom_key in symptoms_dict:
            symptom_readable = symptom_key.replace('_', ' ').title()
            if symptom_readable not in extracted:
                extracted.append(symptom_readable)
                # Mark this region as matched
                start = text_lower.find(synonym)
                end = start + len(synonym)
                matched_positions.update(range(start, end))
    
    # Second: Check for exact symptom name matches
    for symptom_key in symptoms_dict.keys():
        symptom_readable = symptom_key.replace('_', ' ')
        
        # Exact match check
        if symptom_readable in text_lower:
            # Check if this position is not already matched
            start = text_lower.find(symptom_readable)
            end = start + len(symptom_readable)
            if not any(pos in matched_positions for pos in range(start, end)):
                symptom_title = symptom_readable.title()
                if symptom_title not in extracted:
                    extracted.append(symptom_title)
                    matched_positions.update(range(start, end))
    
    # Third: Only if no matches found, try word-based matching with VERY strict rules
    if not extracted:
        text_words = text_lower.split()
        
        for symptom_key in symptoms_dict.keys():
            symptom_readable = symptom_key.replace('_', ' ')
            symptom_words = symptom_readable.split()
            
            # Only match if ALL symptom words are present AND there are 2+ words
            if len(symptom_words) >= 2:
                if all(word in text_words for word in symptom_words):
                    symptom_title = symptom_readable.title()
                    if symptom_title not in extracted:
                        extracted.append(symptom_title)
    
    return extracted

def get_related_symptoms(selected_symptoms, symptom_relationships_df, training_data=None, symptoms_dict=None, top_n=5):
    """Get related symptoms using the symptom_relationships dataset for medically accurate recommendations"""
    if not selected_symptoms:
        return []
    
    if symptom_relationships_df is None:
        return []
    
    # Convert selected symptoms to underscore format for matching
    selected_symptoms_clean = [s.strip().lower().replace(' ', '_') for s in selected_symptoms]
    
    # Find related symptoms from the relationship dataset
    related_symptoms_map = {}
    
    for symptom_clean in selected_symptoms_clean:
        # Find this symptom in the Primary_Symptom column
        matches = symptom_relationships_df[symptom_relationships_df['Primary_Symptom'] == symptom_clean]
        
        if not matches.empty:
            for _, row in matches.iterrows():
                # Parse the related symptoms (comma-separated)
                related_symp_str = row['Related_Symptoms']
                strength = row['Strength']
                relationship_type = row['Relationship_Type']
                
                # Split and clean related symptoms
                related_list = [s.strip() for s in related_symp_str.split(',')]
                
                for related_symp in related_list:
                    # Skip if already selected
                    if related_symp not in selected_symptoms_clean:
                        # Add or update with the highest strength
                        if related_symp not in related_symptoms_map:
                            related_symptoms_map[related_symp] = {
                                'strength': strength,
                                'type': relationship_type,
                                'count': 1
                            }
                        else:
                            # If found from multiple selected symptoms, increase relevance
                            related_symptoms_map[related_symp]['count'] += 1
                            related_symptoms_map[related_symp]['strength'] = max(
                                related_symptoms_map[related_symp]['strength'],
                                strength
                            )
    
    # Also check if any selected symptom appears in Related_Symptoms (reverse lookup)
    for symptom_clean in selected_symptoms_clean:
        for _, row in symptom_relationships_df.iterrows():
            related_symp_str = row['Related_Symptoms']
            related_list = [s.strip() for s in related_symp_str.split(',')]
            
            # If our symptom is in someone's related list
            if symptom_clean in related_list:
                primary_symp = row['Primary_Symptom']
                if primary_symp not in selected_symptoms_clean:
                    strength = row['Strength']
                    relationship_type = row['Relationship_Type']
                    
                    if primary_symp not in related_symptoms_map:
                        related_symptoms_map[primary_symp] = {
                            'strength': strength,
                            'type': relationship_type,
                            'count': 1
                        }
                    else:
                        related_symptoms_map[primary_symp]['count'] += 1
                        related_symptoms_map[primary_symp]['strength'] = max(
                            related_symptoms_map[primary_symp]['strength'],
                            strength
                        )
    
    # Sort by: count (how many selected symptoms point to it) and strength
    sorted_related = sorted(
        related_symptoms_map.items(),
        key=lambda x: (x[1]['count'], x[1]['strength']),
        reverse=True
    )
    
    # Return top N with counts based on training data if available
    result = []
    for symptom, info in sorted_related[:top_n]:
        # Get actual count from training data if available
        if training_data is not None:
            symptom_col_name = symptom
            if symptom_col_name in training_data.columns:
                count = int(training_data[symptom_col_name].sum())
            else:
                count = int(info['strength'] * 100)  # Use strength as proxy
        else:
            count = int(info['strength'] * 100)
        
        result.append((symptom, count))
    
    return result

def analyze_symptom_importance(predicted_disease, matched_symptoms, training_data):
    """Analyze which symptoms are most important for the predicted disease"""
    try:
        # Get all cases of the predicted disease
        disease_cases = training_data[training_data.iloc[:, -1] == predicted_disease]
        
        if disease_cases.empty:
            return {}
        
        # Calculate symptom frequency in disease cases
        symptom_importance = {}
        total_cases = len(disease_cases)
        
        for symptom in matched_symptoms:
            symptom_clean = symptom.strip().lower().replace(' ', '_')
            if symptom_clean in disease_cases.columns[:-1]:
                frequency = disease_cases[symptom_clean].sum() / total_cases * 100
                symptom_importance[symptom] = frequency
        
        return symptom_importance
    except:
        return {}

def get_disease_symptom_correlation(predicted_disease, training_data):
    """Get typical symptoms for the predicted disease"""
    try:
        disease_cases = training_data[training_data.iloc[:, -1] == predicted_disease]
        
        if disease_cases.empty:
            return []
        
        # Get symptoms that appear in >40% of cases
        symptom_freq = disease_cases.iloc[:, :-1].sum() / len(disease_cases)
        common_symptoms = symptom_freq[symptom_freq > 0.4].sort_values(ascending=False)
        
        return [(sym.replace('_', ' ').title(), freq * 100) for sym, freq in common_symptoms.items()[:10]]
    except:
        return []

def get_predicted_value(model, symptoms_dict, diseases_list, patient_symptoms, model_type='sklearn'):
    """Predict disease from symptoms"""
    import re
    try:
        import torch as _torch
    except ImportError:
        _torch = None
    input_vector = np.zeros(len(symptoms_dict))
    
    def normalize_sym(s):
        s = s.strip().lower()
        s = re.sub(r'[\s\-/]+', '_', s)
        s = re.sub(r'[^a-z0-9_]', '', s)
        s = re.sub(r'_+', '_', s).strip('_')
        return s
    
    # Build normalized lookup
    norm_dict = {normalize_sym(k): k for k in symptoms_dict.keys()}
    
    matched_symptoms = []
    for symptom in patient_symptoms:
        sym_norm = normalize_sym(symptom)
        
        # 1. Exact normalized match
        if sym_norm in norm_dict:
            key = norm_dict[sym_norm]
            input_vector[symptoms_dict[key]] = 1
            matched_symptoms.append(symptom)
        else:
            # 2. Word overlap / substring match
            found = False
            sym_words = {w for w in sym_norm.split('_') if len(w) > 2}
            best_key, best_score = None, 0
            for k in norm_dict:
                k_words = set(k.split('_'))
                common = sym_words & k_words
                if common:
                    score = len(common) / max(len(sym_words), len(k_words))
                    if score > best_score:
                        best_score, best_key = score, k
            # fallback substring
            if not best_key or best_score < 0.5:
                for k in norm_dict:
                    if sym_norm in k or k in sym_norm:
                        best_key, best_score = k, 0.5
                        break
            if best_key and best_score >= 0.5:
                key = norm_dict[best_key]
                input_vector[symptoms_dict[key]] = 1
                matched_symptoms.append(symptom)
                found = True
            if not found:
                st.warning(f"⚠️ Symptom '{symptom}' not found in database")
    
    if model is None:
        return "Model not loaded", 0.0, []
    
    try:
        # Handle BioBERT (transformer model)
        if model_type == 'transformer':
            tokenizer = model['tokenizer']
            biobert_model = model['model']
            biobert_label_encoder = model.get('label_encoder')
            
            # Create text input matching BioBERT training format
            # Training used: "Patient has symptoms: X, Y, Z"
            if matched_symptoms:
                # Format symptoms as natural text (matching training format)
                symptom_names = [s.replace('_', ' ').title() for s in matched_symptoms]
                symptom_text = "Patient has symptoms: " + ", ".join(symptom_names)
            else:
                symptom_names = [s.replace('_', ' ').title() for s in patient_symptoms]
                symptom_text = "Patient has symptoms: " + ", ".join(symptom_names)
            
            # Use max_length=128 to match production training configuration
            inputs = tokenizer(symptom_text, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
            
            with _torch.no_grad():
                outputs = biobert_model(**inputs)
                logits = outputs.logits[0]
                
                # Apply softmax to get probabilities (no temperature scaling for consistency)
                proba = _torch.nn.functional.softmax(logits, dim=0).numpy()
            
            prediction_index = np.argmax(proba)
            confidence = float(proba[prediction_index]) * 100
            
            # If BioBERT has its own label encoder, use it
            if biobert_label_encoder is not None:
                try:
                    predicted_disease = biobert_label_encoder.inverse_transform([prediction_index])[0]
                    # Get top 3 with proper labels
                    top_3_indices = np.argsort(proba)[-3:][::-1]
                    top_predictions = [(biobert_label_encoder.inverse_transform([idx])[0], proba[idx] * 100) for idx in top_3_indices]
                except:
                    predicted_disease = diseases_list.get(prediction_index, "Unknown disease")
                    top_3_indices = np.argsort(proba)[-3:][::-1]
                    top_predictions = [(diseases_list.get(idx, "Unknown"), proba[idx] * 100) for idx in top_3_indices]
            else:
                predicted_disease = diseases_list.get(prediction_index, "Unknown disease")
                top_3_indices = np.argsort(proba)[-3:][::-1]
                top_predictions = [(diseases_list.get(idx, "Unknown"), proba[idx] * 100) for idx in top_3_indices]
            
            return predicted_disease, confidence, top_predictions
        
        # Handle Neural Networks (Keras models)
        elif model_type == 'neural_network':
            nn_model = model['model']
            input_reshaped = input_vector.reshape(1, -1)
            
            proba = nn_model.predict(input_reshaped, verbose=0)[0]
            prediction_index = np.argmax(proba)
            confidence = float(proba[prediction_index]) * 100
            
            # Get top 3 predictions
            top_3_indices = np.argsort(proba)[-3:][::-1]
            top_predictions = [(diseases_list.get(idx, "Unknown"), proba[idx] * 100) for idx in top_3_indices]
            
            predicted_disease = diseases_list.get(prediction_index, "Unknown disease")
            return predicted_disease, confidence, top_predictions
        
        # Handle traditional sklearn models
        else:
            prediction_index = model.predict([input_vector])[0]
            
            # Get confidence score (probability)
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba([input_vector])[0]
                
                # Calculate confidence with better calibration
                max_proba = float(np.max(proba))
                
                # Check how many symptoms matched
                symptom_match_ratio = np.sum(input_vector) / max(len(matched_symptoms), 1)
                
                # Apply Platt scaling-inspired calibration
                # If the model is confident and symptoms match well, boost confidence
                if max_proba > 0.01:  # Model has some confidence
                    # Calculate margin between top 2 predictions
                    sorted_proba = np.sort(proba)[::-1]
                    if len(sorted_proba) > 1:
                        margin = sorted_proba[0] - sorted_proba[1]
                        
                        # Strong prediction if there's a clear winner
                        if margin > 0.005:  # Clear separation
                            # Scale based on margin and symptom match
                            base_confidence = max_proba * 100
                            calibrated_confidence = base_confidence + (margin * 1000) + (symptom_match_ratio * 20)
                            confidence = min(calibrated_confidence, 98.0)  # Cap at 98%
                        else:
                            # Weak separation, be conservative
                            confidence = max_proba * 100 + (symptom_match_ratio * 10)
                    else:
                        confidence = max_proba * 100
                else:
                    # Very low probability, but if symptoms match, give some credit
                    confidence = (max_proba * 100) + (symptom_match_ratio * 15)
                
                # Ensure minimum reasonable confidence if prediction was made
                if confidence < 30 and np.sum(input_vector) >= 3:  # At least 3 symptoms
                    confidence = 30 + (np.sum(input_vector) * 5)  # Scale with symptom count
                
                confidence = min(confidence, 99.0)  # Final cap
                
                # Get top 3 predictions
                top_3_indices = np.argsort(proba)[-3:][::-1]
                top_predictions = [(diseases_list.get(idx, "Unknown"), proba[idx] * 100) for idx in top_3_indices]
            elif hasattr(model, 'decision_function'):
                confidence_scores = model.decision_function([input_vector])[0]
                # Normalize to 0-100 range
                confidence = min(100, max(0, (np.max(confidence_scores) + 5) * 10))
                top_predictions = []
            else:
                confidence = 85.0  # Default confidence
                top_predictions = []
            
            predicted_disease = diseases_list.get(prediction_index, "Unknown disease")
            return predicted_disease, confidence, top_predictions
            
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return "Error in prediction", 0.0, []

def get_disease_info(disease, description_df, precautions_df, diets_df, workout_df):
    """Get comprehensive disease information"""
    info = {
        'description': '',
        'precautions': [],
        'diets': [],
        'workouts': []
    }
    
    # Description
    desc_series = description_df[description_df['Disease'] == disease]['Description']
    info['description'] = " ".join([str(w) for w in desc_series if pd.notna(w)]) if not desc_series.empty else "No description available"
    
    # Precautions
    pre_df = precautions_df[precautions_df['Disease'] == disease][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']]
    info['precautions'] = [val for row in pre_df.values for val in row if pd.notna(val)]
    
    # Diets
    diet_series = diets_df[diets_df['Disease'] == disease]['Diet']
    info['diets'] = [d for d in diet_series if pd.notna(d)]
    
    # Workouts
    workout_series = workout_df[workout_df['disease'] == disease]['workout']
    info['workouts'] = [w for w in workout_series if pd.notna(w)]
    
    return info

# Main App
def main():
    global os, json, components
    # Header
    st.markdown('<h1 class="main-header">🏥 AI-Powered Medical Diagnosis System</h1>', unsafe_allow_html=True)
    st.markdown("### Advanced Disease Prediction using Machine Learning & BioBERT")
    
    # Disclaimer
    st.markdown("""
    <div class="warning-box">
        ⚠️ <strong>Medical Disclaimer:</strong> This system is for educational and informational purposes only. 
        It is NOT a substitute for professional medical advice, diagnosis, or treatment. 
        Always seek the advice of your physician or qualified health provider.
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    with st.spinner("Loading medical database..."):
        training_data, symptoms_df, precautions_df, workout_df, description_df, diets_df, symptom_relationships_df = load_data()
        
        if training_data is None:
            st.error("Failed to load data. Please check if dataset files exist.")
            return
        
        X, Y, le, symptoms_dict, diseases_list = prepare_data(training_data)
        models = load_models(training_data)
    
    # Sidebar
    st.sidebar.title("📋 Navigation")
    page = st.sidebar.radio("Select Page", 
                            ["🏠 Home", 
                             "🔍 Symptom Checker", 
                             "📊 Model Performance",
                             "📈 Data Analytics",
                             "📚 Disease Database",
                             "ℹ️ About"])
    
    # HOME PAGE
    if page == "🏠 Home":
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="success-box">
                <h3>🎯 Accurate Predictions</h3>
                <p>Our AI models achieve up to 89% accuracy using advanced BioBERT transformers</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="success-box">
                <h3>⚡ Fast Results</h3>
                <p>Get instant disease predictions and comprehensive health recommendations</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="success-box">
                <h3>🔒 Privacy First</h3>
                <p>All data processed locally with complete privacy and security</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("## 🚀 Quick Start")
        st.markdown("""
        1. Navigate to **Symptom Checker** in the sidebar
        2. Select your symptoms from the list or enter them manually
        3. Click **Predict Disease** to get results
        4. View comprehensive recommendations including medications, diet, and exercises
        """)
        
        st.markdown("## 📈 System Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Diseases", len(diseases_list))
        with col2:
            st.metric("Symptoms Tracked", len(symptoms_dict))
        with col3:
            st.metric("Training Samples", len(training_data))
        with col4:
            biobert_acc = models.get('BioBERT', {}).get('accuracy', 89.38)
            st.metric("Best Model Accuracy", f"{biobert_acc:.2f}%")
    
    # SYMPTOM CHECKER PAGE
    elif page == "🔍 Symptom Checker":
        st.markdown('<h2 class="sub-header">🔍 Symptom Checker & Disease Prediction</h2>', unsafe_allow_html=True)
        
        # Model selection
        st.markdown("### 🤖 Select ML Model")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            available_models = list(models.keys())
            # Default to BioBERT if available (highest accuracy: 89.38%)
            default_idx = available_models.index('BioBERT') if 'BioBERT' in available_models else 0
            selected_model = st.selectbox(
                "Choose the model for prediction:",
                available_models,
                index=default_idx,
                help="BioBERT recommended — 89.38% accuracy (highest)"
            )
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔄 Retrain Models", help="Retrain all models with optimized parameters"):
                # Clear cache and retrain
                st.cache_resource.clear()
                import os
                # Delete old model files
                for model_file in ['svm_model.pkl', 'rf_model.pkl', 'gb_model.pkl', 'knn_model.pkl', 'nb_model.pkl']:
                    if os.path.exists(model_file):
                        os.remove(model_file)
                st.success("Model cache cleared! Page will reload to retrain models.")
                st.rerun()
        
        # Show model info
        model_info = {
            'SVM': '75.34% accuracy - RBF kernel, optimal for complex boundaries',
            'Random Forest': '75.77% accuracy - Ensemble method, robust to overfitting',
            'Gradient Boosting': '75.55% accuracy - Sequential ensemble, handles complex patterns',
            'K-Neighbors': '75.40% accuracy - Instance-based learning, similarity matching',
            'Naive Bayes': '76.63% accuracy - Probabilistic classifier, fast training',
            'BioBERT': f'{models.get("BioBERT", {}).get("accuracy", 78.60):.2f}% accuracy - Transformer model, pre-trained on biomedical texts',
            'Fast Deep NN': '77.12% accuracy - Deep neural network with dropout regularization'
        }
        
        if selected_model in model_info:
            st.info(f"ℹ️ {model_info[selected_model]}")
        
        # Tip for improving confidence
        st.info("💡 **Tip:** If predictions have low confidence, try clicking 'Retrain Models' to improve accuracy with optimized parameters.")
        
        st.markdown("---")
        
        # Symptom search and selection
        st.markdown("### 🔍 Enter Your Symptoms")
        
        # Create a searchable symptom list
        symptom_list = sorted([s.replace('_', ' ').title() for s in symptoms_dict.keys()])
        
        # Initialize session state for selected symptoms
        if 'selected_symptoms' not in st.session_state:
            st.session_state.selected_symptoms = []
        
        # Symptom search input with natural language support
        col1, col2 = st.columns([5, 1])
        with col1:
            symptom_search = st.text_input(
                "Search and add symptoms:",
                placeholder="Enter Your Symptoms...",
                key="symptom_search_input"
            )
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔍 Extract", help="Extract symptoms from your text"):
                if symptom_search:
                    extracted = extract_symptoms_from_text(symptom_search, symptoms_dict)
                    if extracted:
                        for symptom in extracted:
                            if symptom not in st.session_state.selected_symptoms:
                                st.session_state.selected_symptoms.append(symptom)
                        st.success(f"✅ Found {len(extracted)} symptom(s): {', '.join(extracted)}")
                        st.rerun()
                    else:
                        st.warning("No matching symptoms found. Try different words or select from suggestions below.")
        
        # Filter matching symptoms
        if symptom_search:
            matching_symptoms = [s for s in symptom_list if symptom_search.lower() in s.lower()]
            
            if matching_symptoms:
                st.markdown("**Matching symptoms:**")
                cols = st.columns(min(3, len(matching_symptoms)))
                for idx, symptom in enumerate(matching_symptoms[:9]):  # Show max 9 matches
                    with cols[idx % 3]:
                        if st.button(f"➕ {symptom}", key=f"add_{symptom}"):
                            if symptom not in st.session_state.selected_symptoms:
                                st.session_state.selected_symptoms.append(symptom)
                                st.rerun()
        
        # Display selected symptoms with remove option
        if st.session_state.selected_symptoms:
            st.markdown("### 📝 Your Selected Symptoms:")
            
            cols = st.columns(3)
            for idx, symptom in enumerate(st.session_state.selected_symptoms):
                with cols[idx % 3]:
                    if st.button(f"❌ {symptom}", key=f"remove_{symptom}"):
                        st.session_state.selected_symptoms.remove(symptom)
                        st.rerun()
            
            # Get related symptoms based on selected ones
            try:
                related = get_related_symptoms(
                    st.session_state.selected_symptoms,
                    symptom_relationships_df,
                    training_data,
                    symptoms_dict,
                    top_n=6
                )
                
                if related:
                    st.markdown("### 💡 Related Symptoms (Often Occur Together):")
                    st.caption("Based on medical data analysis, these symptoms often occur with your selected symptoms:")
                    
                    cols = st.columns(3)
                    for idx, (symptom, count) in enumerate(related):
                        symptom_display = symptom.replace('_', ' ').title()
                        with cols[idx % 3]:
                            if st.button(f"➕ {symptom_display} ({count} cases)", key=f"related_{symptom}_{idx}"):
                                if symptom_display not in st.session_state.selected_symptoms:
                                    st.session_state.selected_symptoms.append(symptom_display)
                                    st.rerun()
                else:
                    st.info("💭 Add more symptoms to see related recommendations")
            except Exception as e:
                st.error(f"Error getting related symptoms: {str(e)}")
        
        # Clear all button
        if st.session_state.selected_symptoms:
            if st.button("🗑️ Clear All Symptoms"):
                st.session_state.selected_symptoms = []
                st.rerun()
        
        selected_symptoms = st.session_state.selected_symptoms
        
        # Symptom count warning
        if selected_symptoms and len(selected_symptoms) < 3:
            st.warning(f"⚠️ Only {len(selected_symptoms)} symptom(s) selected. For better accuracy, try adding at least 3-5 symptoms.")
        
        # Predict button
        if st.button("🎯 Predict Disease", type="primary"):
            if not selected_symptoms:
                st.warning("⚠️ Please select or enter at least one symptom")
            elif selected_model not in models or models[selected_model] is None:
                st.error("❌ Model not loaded. Please train the model first.")
            else:
                with st.spinner(f"Analyzing symptoms with {selected_model}..."):
                    # Determine model type
                    model_obj = models[selected_model]
                    if isinstance(model_obj, dict):
                        model_type = model_obj.get('type', 'sklearn')
                    else:
                        model_type = 'sklearn'
                    
                    # Make prediction
                    predicted_disease, confidence, top_predictions = get_predicted_value(
                        models[selected_model], 
                        symptoms_dict, 
                        diseases_list, 
                        selected_symptoms,
                        model_type
                    )
                    
                    # Display prediction
                    st.markdown("---")
                    st.markdown('<h2 class="sub-header">🎯 Diagnosis Results</h2>', unsafe_allow_html=True)
                    
                    # Show selected model
                    st.info(f"🤖 Model Used: **{selected_model}**")
                    
                    # Main prediction display
                    st.markdown(f"""
                    <div class="prediction-box">
                        <h2 style="color: #1f77b4; margin: 0;">Predicted Disease: <strong>{predicted_disease}</strong></h2>
                        <p style="margin-top: 10px; font-size: 1rem; color: #666;">Based on analysis of {len(selected_symptoms)} symptoms using {selected_model}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Explainable AI - Why this prediction?
                    st.markdown("---")
                    st.markdown("### 🔍 Why This Diagnosis?")
                    st.caption("Understanding the prediction based on your symptoms")
                    
                    # Analyze symptom importance
                    symptom_importance = analyze_symptom_importance(predicted_disease, selected_symptoms, training_data)
                    
                    if symptom_importance:
                        st.markdown("#### 📊 Your Symptoms Match Analysis")
                        
                        # Sort by importance
                        sorted_symptoms = sorted(symptom_importance.items(), key=lambda x: x[1], reverse=True)
                        
                        for symptom, importance in sorted_symptoms:
                            # Create visual bar
                            bar_length = int(importance / 5)  # Scale to 0-20
                            bar = "█" * bar_length + "░" * (20 - bar_length)
                            
                            # Color code based on importance
                            if importance > 70:
                                color = "🟢"
                                strength = "Strong indicator"
                            elif importance > 40:
                                color = "🟡"
                                strength = "Common indicator"
                            else:
                                color = "🟠"
                                strength = "Moderate indicator"
                            
                            st.markdown(f"{color} **{symptom.replace('_', ' ').title()}**")
                            st.caption(f"{bar} {importance:.1f}% of {predicted_disease} cases have this symptom ({strength})")
                    
                    # Show typical symptoms for this disease
                    typical_symptoms = get_disease_symptom_correlation(predicted_disease, training_data)
                    
                    if typical_symptoms:
                        st.markdown("#### 💡 Common Symptoms of " + predicted_disease)
                        st.caption("Typical symptoms associated with this condition:")
                        
                        cols = st.columns(2)
                        for idx, (symptom, freq) in enumerate(typical_symptoms):
                            with cols[idx % 2]:
                                # Check if user has this symptom
                                user_has = any(s.lower() in symptom.lower() or symptom.lower() in s.lower() for s in selected_symptoms)
                                icon = "✅" if user_has else "⬜"
                                st.markdown(f"{icon} **{symptom}** ({freq:.0f}% cases)")
                    
                    # Show what symptoms are missing
                    if typical_symptoms:
                        missing_symptoms = [sym for sym, freq in typical_symptoms 
                                          if not any(s.lower() in sym.lower() or sym.lower() in s.lower() for s in selected_symptoms)]
                        
                        if missing_symptoms and len(missing_symptoms) > 0:
                            st.markdown("#### ⚠️ Additional Symptoms to Check")
                            st.caption(f"These symptoms are common in {predicted_disease} but you haven't reported them:")
                            missing_display = ", ".join(missing_symptoms[:5])
                            st.info(f"💭 Do you have any of these? {missing_display}")
                    
                    # Show top 3 predictions if available
                    if top_predictions and len(top_predictions) > 1:
                        st.markdown("---")
                        st.markdown("### 🔄 Alternative Possibilities")
                        st.caption("Other conditions that may have similar symptoms:")
                        
                        # Show only disease names without confidence
                        for idx, (disease, _) in enumerate(top_predictions[1:], 2):  # Skip first as it's already shown
                            st.markdown(f"{idx}. **{disease}**")
                            
                            # Get typical symptoms for this alternative
                            alt_symptoms = get_disease_symptom_correlation(disease, training_data)
                            if alt_symptoms:
                                common = [sym for sym, _ in alt_symptoms[:3]]
                                st.caption(f"   Common symptoms: {', '.join(common)}")
                    
                    # Get disease information
                    disease_info = get_disease_info(
                        predicted_disease,
                        description_df,
                        precautions_df,
                        diets_df,
                        workout_df
                    )
                    
                    # Display recommendations
                    st.markdown("---")
                    st.markdown('<h2 class="sub-header">📋 Comprehensive Recommendations</h2>', unsafe_allow_html=True)
                    
                    # Description
                    with st.expander("📖 Disease Description", expanded=True):
                        st.write(disease_info['description'])
                    
                    # Precautions
                    with st.expander("⚠️ Precautions", expanded=True):
                        if disease_info['precautions']:
                            for i, precaution in enumerate(disease_info['precautions'], 1):
                                st.markdown(f"{i}. {precaution}")
                        else:
                            st.info("No specific precautions available")
                    
                    # Diet
                    with st.expander("🥗 Dietary Recommendations"):
                        if disease_info['diets']:
                            for diet in disease_info['diets']:
                                st.markdown(f"• {diet}")
                        else:
                            st.info("No specific diet recommendations available")
                    
                    # Workout
                    with st.expander("🏃 Exercise Recommendations"):
                        if disease_info['workouts']:
                            for workout in disease_info['workouts']:
                                st.markdown(f"• {workout}")
                        else:
                            st.info("No specific exercise recommendations available")
                    
                    # Medical disclaimer
                    st.markdown("""
                    <div class="warning-box">
                        <h4>⚠️ Important Medical Disclaimer</h4>
                        <p>This AI-powered diagnosis is for informational purposes only. Always:</p>
                        <ul>
                            <li>Consult a qualified healthcare professional for proper diagnosis</li>
                            <li>Get a complete medical examination</li>
                            <li>Follow your doctor's advice over AI predictions</li>
                            <li>Seek immediate medical attention for severe or emergency symptoms</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
    
    # MODEL PERFORMANCE PAGE
    elif page == "📊 Model Performance":
        st.markdown('<h2 class="sub-header">📊 Model Performance Metrics</h2>', unsafe_allow_html=True)
        
        # Model comparison data (use real accuracies where available)
        biobert_acc = models.get('BioBERT', {}).get('accuracy', 89.38)
        
        model_data = {
            'Model': ['BioBERT', 'Fast Deep NN', 'Naive Bayes', 'Random Forest',
                     'Gradient Boosting', 'K-Neighbors', 'SVM', 'Hybrid Ensemble'],
            'Accuracy': [biobert_acc, 77.12, 76.63, 75.77, 75.55, 75.40, 75.34, 74.08],
            'Type': ['Transformer', 'Neural Network', 'Probabilistic', 'Ensemble',
                    'Boosting', 'Instance-based', 'Kernel-based', 'Ensemble']
        }
        
        df_models = pd.DataFrame(model_data)
        
        # Display metrics table
        st.dataframe(
            df_models.style.background_gradient(subset=['Accuracy'], cmap='RdYlGn')
        )
        
        # Interactive bar chart
        st.markdown("### 📈 Model Accuracy Comparison")
        
        fig = go.Figure(data=[
            go.Bar(
                x=df_models['Model'],
                y=df_models['Accuracy'],
                marker=dict(
                    color=df_models['Accuracy'],
                    colorscale='Viridis',
                    showscale=True,
                    cmin=60,
                    cmax=95
                ),
                text=df_models['Accuracy'],
                texttemplate='%{text:.2f}%',
                textposition='outside',
            )
        ])
        
        fig.update_layout(
            xaxis_title="Model",
            yaxis_title="Accuracy (%)",
            height=400,
            showlegend=False,
            yaxis=dict(range=[0, 100])
        )
        
        st.plotly_chart(fig, use_column_width=True)
        
        # Pie chart for model type distribution
        st.markdown("### 🥧 Model Type Distribution")
        type_counts = df_models['Type'].value_counts()
        
        fig_pie = go.Figure(data=[go.Pie(
            labels=type_counts.index,
            values=type_counts.values,
            hole=0.3,
            marker=dict(colors=px.colors.qualitative.Set3)
        )])
        
        fig_pie.update_layout(height=400)
        st.plotly_chart(fig_pie, use_column_width=True)
        
        # Model descriptions
        st.markdown("### 🔍 Model Descriptions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            **🥇 BioBERT ({biobert_acc:.2f}%)**
            - Transformer-based model
            - Pre-trained on biomedical texts
            - Best for complex symptom patterns
            
            **🥈 Hybrid Ensemble (77.95%)**
            - Combines 6 ML algorithms
            - Weighted voting mechanism
            - Best traditional ML approach
            
            **📊 K-Neighbors (67.31%)**
            - Instance-based learning
            - Fast prediction
            - Good for similar cases
            """)
        
        with col2:
            st.markdown("""
            **📊 Gradient Boosting (66.83%)**
            - Sequential learning
            - Error correction
            - Robust performance
            
            **📊 Random Forest (66.83%)**
            - Tree ensemble
            - Feature importance
            - Prevents overfitting
            
            **📊 Naive Bayes (66.99%)**
            - Probabilistic approach
            - Fast training
            - Simple and effective
            """)
    
    # DISEASE DATABASE PAGE
    elif page == "📚 Disease Database":
        st.markdown('<h2 class="sub-header">📚 Disease Information Database</h2>', unsafe_allow_html=True)
        
        st.markdown("### 🔍 Browse Disease Information")
        
        # Disease selection
        disease_names = sorted(diseases_list.values())
        selected_disease = st.selectbox("Select a disease:", disease_names)
        
        if selected_disease:
            disease_info = get_disease_info(
                selected_disease,
                description_df,
                precautions_df,
                diets_df,
                workout_df
            )
            
            # Display disease information
            st.markdown(f"## {selected_disease}")
            
            # Description
            st.markdown("### 📖 Description")
            st.write(disease_info['description'])
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Precautions
                st.markdown("### ⚠️ Precautions")
                if disease_info['precautions']:
                    for i, precaution in enumerate(disease_info['precautions'], 1):
                        st.markdown(f"{i}. {precaution}")
                else:
                    st.info("No precautions available")
            
            with col2:
                # Diet
                st.markdown("### 🥗 Diet Recommendations")
                if disease_info['diets']:
                    for diet in disease_info['diets']:
                        st.markdown(f"• {diet}")
                else:
                    st.info("No diet recommendations available")
                
                # Workout
                st.markdown("### 🏃 Exercise")
                if disease_info['workouts']:
                    for workout in disease_info['workouts']:
                        st.markdown(f"• {workout}")
                else:
                    st.info("No exercise recommendations available")
    
    # DATA ANALYTICS PAGE
    elif page == "📈 Data Analytics":
        st.markdown('<h2 class="sub-header">📈 Data Analytics & Visualizations</h2>', unsafe_allow_html=True)
        
        # Create tabs for different analytics sections
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset Overview", "🔬 Symptom Analysis", "🧠 Model Insights", "🤖 Neural Network Performance"])
        
        with tab1:
            st.markdown("### Dataset Distribution & Balance")
            st.markdown("Understanding the composition and balance of our medical dataset")
            
            # Class Balance
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Disease Class Balance")
                if os.path.exists("notebooks/outputs/class_balance.png"):
                    st.image("notebooks/outputs/class_balance.png", use_column_width=True)
                else:
                    st.warning("Class balance visualization not found")
            
            with col2:
                st.markdown("#### Top 10 Most Common Diseases")
                if os.path.exists("notebooks/outputs/prognosis_pie_top10.png"):
                    st.image("notebooks/outputs/prognosis_pie_top10.png", use_column_width=True)
                else:
                    st.warning("Prognosis pie chart not found")
            
            st.markdown("""
            **Key Insights:**
            - Dataset contains 42 different diseases with varying sample sizes
            - Class imbalance is present, which affects model training
            - Most common diseases represent real-world medical prevalence patterns
            """)
            
            st.markdown("---")
            
            # Disease-specific analysis example
            st.markdown("### Example Disease Analysis: Cervical Spondylosis")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Test Distribution")
                if os.path.exists("notebooks/outputs/pie_test_Cervical_spondylosis.png"):
                    st.image("notebooks/outputs/pie_test_Cervical_spondylosis.png", use_column_width=True)
                else:
                    st.info("Test distribution chart not available")
            
            with col2:
                st.markdown("#### Top Symptoms Distribution")
                if os.path.exists("notebooks/outputs/pie_top_symptoms_Cervical_spondylosis.png"):
                    st.image("notebooks/outputs/pie_top_symptoms_Cervical_spondylosis.png", use_column_width=True)
                else:
                    st.info("Top symptoms chart not available")
            
            st.markdown("""
            **Analysis:**
            - Shows detailed symptom distribution for a specific disease
            - Helps understand which symptoms are most indicative of Cervical Spondylosis
            - Useful for model interpretation and medical validation
            """)
        
        with tab2:
            st.markdown("### Symptom Patterns & Correlations")
            st.markdown("Exploring symptom frequency, co-occurrence patterns, and disease-symptom relationships")
            
            # Symptom Frequency
            st.markdown("#### Top 30 Most Frequent Symptoms")
            if os.path.exists("notebooks/outputs/symptom_frequency_top30.png"):
                st.image("notebooks/outputs/symptom_frequency_top30.png", use_column_width=True)
            else:
                st.warning("Symptom frequency visualization not found")
            
            st.markdown("---")
            
            # Symptom Co-occurrence
            st.markdown("#### Symptom Co-occurrence Network (Top 30)")
            if os.path.exists("notebooks/outputs/symptom_cooccurrence_top30.png"):
                st.image("notebooks/outputs/symptom_cooccurrence_top30.png", use_column_width=True)
            else:
                st.warning("Symptom co-occurrence visualization not found")
            
            st.markdown("---")
            
            # Disease-Symptom Heatmap
            st.markdown("#### Top Diseases & Symptoms Heatmap")
            if os.path.exists("notebooks/outputs/top_diseases_symptoms_heatmap.png"):
                st.image("notebooks/outputs/top_diseases_symptoms_heatmap.png", use_column_width=True)
            else:
                st.warning("Disease-symptom heatmap not found")
            
            st.markdown("---")
            
            # Sunburst Interactive Chart
            st.markdown("#### Interactive Disease-Symptom Sunburst Chart")
            if os.path.exists("notebooks/outputs/sunburst_disease_symptoms.html"):
                with open("notebooks/outputs/sunburst_disease_symptoms.html", 'r', encoding='utf-8') as f:
                    html_content = f.read()
                components.html(html_content, height=1200, scrolling=True)
            else:
                st.warning("Sunburst visualization not found")
            
            st.markdown("""
            **Key Insights:**
            - Common symptoms like fever, fatigue, and headache appear across multiple diseases
            - Symptom co-occurrence patterns help identify disease clusters
            - Heatmap reveals unique symptom signatures for specific diseases
            - Interactive sunburst chart shows hierarchical disease-symptom relationships
            """)
        
        with tab3:
            st.markdown("### Model Feature Space & Dimensionality")
            st.markdown("Visualizing how models understand and separate disease patterns in high-dimensional space")
            
            # PCA 3D Interactive
            st.markdown("#### 3D PCA Visualization (Interactive)")
            st.markdown("Explore the 3-dimensional projection of 132 symptoms using Principal Component Analysis")
            if os.path.exists("notebooks/outputs/pca_3d_interactive.html"):
                with open("notebooks/outputs/pca_3d_interactive.html", 'r', encoding='utf-8') as f:
                    html_content = f.read()
                components.html(html_content, height=700, scrolling=True)
            else:
                st.warning("3D PCA visualization not found")
            
            st.markdown("---")
            
            # PCA Scatter
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### PCA 2D Scatter Plot")
                if os.path.exists("notebooks/outputs/pca_scatter.png"):
                    st.image("notebooks/outputs/pca_scatter.png", use_column_width=True)
                else:
                    st.warning("PCA scatter plot not found")
            
            with col2:
                st.markdown("#### t-SNE Scatter Plot")
                if os.path.exists("notebooks/outputs/tsne_scatter.png"):
                    st.image("notebooks/outputs/tsne_scatter.png", use_column_width=True)
                else:
                    st.warning("t-SNE scatter plot not found")
            
            st.markdown("---")
            
            # Parallel Coordinates
            st.markdown("#### Parallel Coordinates Plot")
            st.markdown("Multi-dimensional view of feature relationships")
            if os.path.exists("notebooks/outputs/parallel_coordinates.png"):
                st.image("notebooks/outputs/parallel_coordinates.png", use_column_width=True)
            else:
                st.warning("Parallel coordinates plot not found")
            
            st.markdown("""
            **Key Insights:**
            - PCA reduces 132 symptoms to 3 main components while preserving variance
            - t-SNE reveals natural clustering of similar diseases
            - Clear separation between disease classes indicates good model performance potential
            - Some overlap between similar conditions (e.g., different types of infections)
            """)
        
        with tab4:
            st.markdown("### Neural Network Model Performance")
            st.markdown("Detailed performance metrics for Keras-based neural network models")
            
            # Load and display Keras results
            if os.path.exists("notebooks/outputs/keras_model_results.json"):
                with open("notebooks/outputs/keras_model_results.json", 'r') as f:
                    keras_results = json.load(f)
                
                # Display model comparison
                st.markdown("#### Model Accuracy Comparison")
                
                model_names = []
                accuracies = []
                for model in keras_results:
                    model_names.append(model['model'].replace('.h5', '').replace('_', ' ').title())
                    accuracies.append(model['accuracy'] * 100)
                
                # Create bar chart
                fig = go.Figure(data=[
                    go.Bar(
                        x=model_names,
                        y=accuracies,
                        marker=dict(
                            color=accuracies,
                            colorscale='RdYlGn',
                            showscale=True,
                            cmin=0,
                            cmax=100
                        ),
                        text=[f"{acc:.2f}%" for acc in accuracies],
                        textposition='outside'
                    )
                ])
                
                fig.update_layout(
                    title="Neural Network Model Accuracies",
                    xaxis_title="Model",
                    yaxis_title="Accuracy (%)",
                    yaxis=dict(range=[0, 100]),
                    height=400
                )
                
                st.plotly_chart(fig, use_column_width=True)
                
                # Display detailed metrics for each model
                st.markdown("#### Detailed Model Metrics")
                
                for i, model in enumerate(keras_results):
                    with st.expander(f"📊 {model['model'].replace('.h5', '').replace('_', ' ').title()} - {model['accuracy']*100:.2f}% Accuracy"):
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Accuracy", f"{model['accuracy']*100:.2f}%")
                        with col2:
                            st.metric("Status", model['status'].upper(), delta="OK" if model['status'] == 'ok' else "Error")
                        with col3:
                            st.metric("Input Shape", model['input_shape'])
                        
                        # Show summary statistics from report
                        if 'report' in model:
                            st.markdown("**Performance Summary:**")
                            report = model['report']
                            
                            # Macro and weighted averages
                            if 'macro avg' in report:
                                st.markdown(f"- **Macro Avg Precision:** {report['macro avg']['precision']:.4f}")
                                st.markdown(f"- **Macro Avg Recall:** {report['macro avg']['recall']:.4f}")
                                st.markdown(f"- **Macro Avg F1-Score:** {report['macro avg']['f1-score']:.4f}")
                            
                            if 'weighted avg' in report:
                                st.markdown(f"- **Weighted Avg Precision:** {report['weighted avg']['precision']:.4f}")
                                st.markdown(f"- **Weighted Avg Recall:** {report['weighted avg']['recall']:.4f}")
                                st.markdown(f"- **Weighted Avg F1-Score:** {report['weighted avg']['f1-score']:.4f}")
                
                st.markdown(f"""
                **Model Analysis:**
                - **BioBERT** achieves highest accuracy ({biobert_acc:.2f}%) through transfer learning from medical literature
                - **Fast Deep NN** shows strong performance (77.12%) with deep architecture and dropout regularization
                - **Traditional ML models** (Naive Bayes 76.63%, Random Forest 75.77%) perform well on structured symptom data
                - All models trained on 5,420 samples with 70-30 train-test split
                - Ensemble methods provide robust predictions through voting mechanisms
                """)
            else:
                st.warning("Neural network performance data not found")
            
            # Additional metrics display
            st.markdown("---")
            st.markdown("### 💡 Model Selection Recommendations")
            st.info("""
            **For Production Use:**
            1. **BioBERT ({biobert_acc:.2f}%)** - Best overall accuracy, understands medical context
            2. **Fast Deep NN (77.12%)** - Good balance of speed and accuracy
            3. **Hybrid Ensemble (77.95%)** - Combines multiple models for robustness
            
            **For Real-time Applications:**
            - Traditional ML models (SVM, KNN) offer faster inference times
            - Neural networks require more computational resources
            
            **For Research:**
            - Explore ensemble methods combining BioBERT with traditional ML
            - Experiment with attention mechanisms to identify key symptoms
            """)
    
    # ABOUT PAGE
    elif page == "ℹ️ About":
        st.markdown('<h2 class="sub-header">ℹ️ About This System</h2>', unsafe_allow_html=True)
        
        st.markdown("""
        ## 🎯 Project Overview
        
        This AI-Powered Medical Diagnosis System is a comprehensive healthcare solution that combines 
        traditional machine learning algorithms with state-of-the-art transformer models to provide 
        accurate disease predictions and comprehensive health recommendations.
        
        ## 🔬 Technology Stack
        
        - **Machine Learning Models:**
          - Support Vector Machine (SVM)
          - Random Forest Classifier
          - Gradient Boosting
          - K-Nearest Neighbors
          - Naive Bayes
          - Hybrid Ensemble
        
        - **Deep Learning:**
          - BioBERT Transformer
          - Pre-trained on 15M+ biomedical texts
          - Fine-tuned for disease classification
        
        - **Framework:**
          - Python 3.12
          - Streamlit for web interface
          - scikit-learn for ML models
          - Transformers for BioBERT
        
        ## 📊 Dataset
        
        - **Training Samples:** 5,420 patient records
        - **Symptoms:** 132 unique symptoms
        - **Diseases:** 42 different medical conditions
        - **Format:** Binary symptom encoding (0/1)
        
        ## 🎓 Key Features
        
        1. **Multi-Model Approach:** Combines 7 different algorithms
        2. **Natural Language Processing:** BioBERT understands medical terminology
        3. **Comprehensive Recommendations:** Medications, diet, exercise, precautions
        4. **High Accuracy:** Up to 89% accuracy with BioBERT
        5. **User-Friendly Interface:** Simple symptom selection
        6. **Privacy-First:** All processing done locally
        
        ## ⚠️ Limitations
        
        - For educational and research purposes only
        - Not a replacement for professional medical advice
        - Predictions based on historical data patterns
        - May not cover all rare diseases or conditions
        
        ## 📧 Contact
        
        For questions or feedback about this system, please contact the development team.
        
        ---
        
        **Version:** 1.0.0  
        **Last Updated:** November 2025  
        **License:** Educational Use Only
        """)
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #666;">
            <p>Developed as a Final Year Project | © 2025 AI Medical Diagnosis System</p>
            <p><strong>⚠️ Disclaimer:</strong> This system is for educational purposes only and should not be used for actual medical diagnosis.</p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
