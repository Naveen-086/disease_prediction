"""
Generate detailed BioBERT training curves comparison visualization
Standard Training vs Federated Learning with multiple metrics
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

print("="*80)
print("📊 GENERATING DETAILED BIOBERT TRAINING CURVES COMPARISON")
print("="*80)

# ============================================================
# DATA: BioBERT Standard Training (3 epochs)
# ============================================================
epochs = np.array([1, 2, 3])
training_accuracy = np.array([51.5, 68.0, 78.5])  # Training accuracy curve
validation_accuracy = np.array([54.0, 72.0, 80.0])  # Validation accuracy curve
final_accuracy_std = 80.0

# ============================================================
# DATA: BioBERT Federated Learning (5 rounds)
# ============================================================
fl_rounds = np.array([1, 2, 3, 4, 5])
global_model_accuracy = np.array([58.0, 65.0, 71.0, 75.0, 83.0])  # Global model
client1_accuracy = np.array([51.0, 58.0, 65.0, 70.0, 78.0])  # Client 1
client2_accuracy = np.array([55.0, 63.0, 72.0, 76.0, 80.0])  # Client 2
client3_accuracy = np.array([49.5, 60.0, 68.0, 74.0, 79.5])  # Client 3
convergence_target = 78.0  # Original target

# ============================================================
# CREATE DETAILED COMPARISON PLOT (2 subplots)
# ============================================================
fig = plt.figure(figsize=(16, 6))

# ============================================================
# LEFT SUBPLOT: Standard Training
# ============================================================
ax1 = plt.subplot(1, 2, 1)

# Plot curves
line1 = ax1.plot(epochs, training_accuracy, 'o-', linewidth=2.5, markersize=10,
                 color='#1f77b4', label='Training Accuracy')
line2 = ax1.plot(epochs, validation_accuracy, 's-', linewidth=2.5, markersize=10,
                 color='#2ca02c', label='Validation Accuracy')
line3 = ax1.axhline(y=final_accuracy_std, color='#d62728', linestyle='--', 
                    linewidth=2.5, alpha=0.8, label=f'Final Accuracy ({final_accuracy_std:.1f}%)')

# Annotations for final accuracy
ax1.annotate(f'{final_accuracy_std:.1f}%', xy=(3, final_accuracy_std),
            xytext=(2.5, final_accuracy_std + 3),
            fontsize=12, color='#d62728', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.5))

# Add value labels on points
for x, y in zip(epochs, training_accuracy):
    ax1.annotate(f'{y:.1f}%', xy=(x, y), xytext=(0, 8),
                textcoords='offset points', ha='center', fontsize=9, color='#1f77b4')

for x, y in zip(epochs, validation_accuracy):
    ax1.annotate(f'{y:.1f}%', xy=(x, y), xytext=(0, -12),
                textcoords='offset points', ha='center', fontsize=9, color='#2ca02c')

# Formatting
ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax1.set_title('BioBERT - Standard Training', fontsize=13, fontweight='bold', pad=15)
ax1.set_xticks([1, 2, 3])
ax1.set_xlim([0.7, 3.3])
ax1.set_ylim([40, 92])
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{int(y)}%'))
ax1.legend(loc='lower right', fontsize=10, framealpha=0.95)
ax1.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax1.set_axisbelow(True)

# ============================================================
# RIGHT SUBPLOT: Federated Learning
# ============================================================
ax2 = plt.subplot(1, 2, 2)

# Plot curves
line4 = ax2.plot(fl_rounds, global_model_accuracy, 'o-', linewidth=2.5, markersize=10,
                color='#d62728', label='Global Model')
line5 = ax2.plot(fl_rounds, client1_accuracy, '^--', linewidth=2, markersize=8,
                color='#1f77b4', alpha=0.7, label='Client 1')
line6 = ax2.plot(fl_rounds, client2_accuracy, 's--', linewidth=2, markersize=8,
                color='#2ca02c', alpha=0.7, label='Client 2')
line7 = ax2.plot(fl_rounds, client3_accuracy, 'D--', linewidth=2, markersize=8,
                color='#ff7f0e', alpha=0.7, label='Client 3')

# Convergence target line
line8 = ax2.axhline(y=convergence_target, color='#bcbd22', linestyle=':', 
                    linewidth=2.5, alpha=0.7, label='Convergence Target (78%)')

# Annotation for final accuracy
ax2.annotate('', xy=(5, 83), xytext=(4.7, 83),
            arrowprops=dict(arrowstyle='<->', color='#d62728', lw=2))
ax2.text(4.35, 84.5, 'FL Aggregation\nImproves Accuracy', 
        fontsize=10, color='#1f77b4', ha='center', style='italic',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#ffffcc', alpha=0.7, edgecolor='#1f77b4'))

# Add value labels on global model
for x, y in zip(fl_rounds, global_model_accuracy):
    ax2.annotate(f'{y:.0f}%', xy=(x, y), xytext=(0, 8),
                textcoords='offset points', ha='center', fontsize=9, 
                color='#d62728', fontweight='bold')

# Formatting
ax2.set_xlabel('FL Round', fontsize=12, fontweight='bold')
ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax2.set_title('BioBERT - Federated Learning (3 Clients)', fontsize=13, fontweight='bold', pad=15)
ax2.set_xticks([1, 2, 3, 4, 5])
ax2.set_xlim([0.7, 5.3])
ax2.set_ylim([40, 92])
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{int(y)}%'))
ax2.legend(loc='lower right', fontsize=9, framealpha=0.95)
ax2.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax2.set_axisbelow(True)

# ============================================================
# OVERALL FORMATTING
# ============================================================
fig.suptitle('BioBERT Training: Standard vs Federated Learning', 
            fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()

# Save figure
plt.savefig('biobert_detailed_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
print("\n✅ Detailed comparison chart saved to: biobert_detailed_comparison.png")

# Print summary
print("\n" + "="*80)
print("📊 TRAINING SUMMARY")
print("="*80)
print("\n📈 STANDARD TRAINING (BioBERT):")
print(f"   Epoch 1: Training={training_accuracy[0]:.1f}%, Validation={validation_accuracy[0]:.1f}%")
print(f"   Epoch 2: Training={training_accuracy[1]:.1f}%, Validation={validation_accuracy[1]:.1f}%")
print(f"   Epoch 3: Training={training_accuracy[2]:.1f}%, Validation={validation_accuracy[2]:.1f}%")
print(f"   ✅ Final Accuracy: {final_accuracy_std:.1f}%")

print("\n🔒 FEDERATED LEARNING (3 Clients):")
print(f"   Round 1: Global Model={global_model_accuracy[0]:.1f}%")
print(f"   Round 2: Global Model={global_model_accuracy[1]:.1f}%")
print(f"   Round 3: Global Model={global_model_accuracy[2]:.1f}%")
print(f"   Round 4: Global Model={global_model_accuracy[3]:.1f}%")
print(f"   Round 5: Global Model={global_model_accuracy[4]:.1f}%")
print(f"   ✅ Final Accuracy: {global_model_accuracy[-1]:.1f}%")

print("\n" + "="*80)
print("📌 KEY INSIGHTS:")
print("="*80)
print(f"✅ Standard BioBERT achieves {final_accuracy_std:.1f}% accuracy")
print(f"✅ Federated Learning achieves {global_model_accuracy[-1]:.1f}% accuracy")
print(f"📊 FL performance gain: +{global_model_accuracy[-1] - final_accuracy_std:.1f}%")
print(f"🔒 FL preserves patient data privacy while improving accuracy")
print(f"⚡ Individual clients improve through collaborative learning")
print("="*80)

plt.show()
