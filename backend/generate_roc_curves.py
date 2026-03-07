"""
Generate ROC Curves for All Models
"""
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, roc_auc_score
import matplotlib.pyplot as plt

# Load data
print('Loading data...')
df = pd.read_csv('dataset/Training.csv')
X = df.iloc[:, :-1]
Y = df.iloc[:, -1]

le = LabelEncoder()
y_encoded = le.fit_transform(Y)
n_classes = len(le.classes_)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.25, random_state=42)

# Binarize labels for ROC
y_test_bin = label_binarize(y_test, classes=range(n_classes))

# Load models and compute ROC
models_info = {
    'SVM': 'models/svm_model.pkl',
    'Random Forest': 'models/rf_model.pkl',
    'Gradient Boosting': 'models/gb_model.pkl',
    'K-Neighbors': 'models/knn_model.pkl',
    'Naive Bayes': 'models/nb_model.pkl'
}

plt.figure(figsize=(12, 8))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

results = []

for idx, (name, path) in enumerate(models_info.items()):
    try:
        with open(path, 'rb') as f:
            model = pickle.load(f)
        
        if hasattr(model, 'predict_proba'):
            y_score = model.predict_proba(X_test)
            
            # Compute micro-average ROC
            fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
            roc_auc = auc(fpr, tpr)
            
            # Compute macro-average AUC
            macro_auc = roc_auc_score(y_test_bin, y_score, average='macro', multi_class='ovr')
            
            plt.plot(fpr, tpr, color=colors[idx], lw=2, 
                     label=f'{name} (AUC = {roc_auc:.3f})')
            
            results.append({'Model': name, 'Micro AUC': roc_auc, 'Macro AUC': macro_auc})
            print(f'{name}: Micro AUC = {roc_auc:.4f}, Macro AUC = {macro_auc:.4f}')
        else:
            print(f'{name}: No probability prediction available')
    except Exception as e:
        print(f'{name}: Error - {e}')

# Add Deep NN
try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    nn_model = tf.keras.models.load_model('fast_neural_networks/fast_deep_nn.h5')
    y_score_nn = nn_model.predict(X_test, verbose=0)
    
    fpr_nn, tpr_nn, _ = roc_curve(y_test_bin.ravel(), y_score_nn.ravel())
    roc_auc_nn = auc(fpr_nn, tpr_nn)
    macro_auc_nn = roc_auc_score(y_test_bin, y_score_nn, average='macro', multi_class='ovr')
    
    plt.plot(fpr_nn, tpr_nn, color=colors[5], lw=2, 
             label=f'Fast Deep NN (AUC = {roc_auc_nn:.3f})')
    results.append({'Model': 'Fast Deep NN', 'Micro AUC': roc_auc_nn, 'Macro AUC': macro_auc_nn})
    print(f'Fast Deep NN: Micro AUC = {roc_auc_nn:.4f}, Macro AUC = {macro_auc_nn:.4f}')
except Exception as e:
    print(f'Fast Deep NN: Error - {e}')

# Plot diagonal (random classifier)
plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - All Models (Micro-Average)', fontsize=14)
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves_all_models.png', dpi=150, bbox_inches='tight')
print('\n✅ ROC curve saved to: roc_curves_all_models.png')

# Print summary table
print('\n' + '='*60)
print('📊 ROC-AUC SCORES SUMMARY')
print('='*60)
print(f"{'Model':<20} {'Micro AUC':<15} {'Macro AUC':<15}")
print('-'*60)
for r in sorted(results, key=lambda x: x['Micro AUC'], reverse=True):
    print(f"{r['Model']:<20} {r['Micro AUC']:.4f}          {r['Macro AUC']:.4f}")
print('='*60)

plt.show()
