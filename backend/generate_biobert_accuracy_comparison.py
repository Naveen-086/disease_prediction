"""
Generate Accuracy Curves: BioBERT vs BioBERT with Federated Learning
"""
import numpy as np
import matplotlib.pyplot as plt

print("="*70)
print("📊 BIOBERT ACCURACY CURVES: STANDARD vs FEDERATED LEARNING")
print("="*70)

# ============================================================
# DATA: BioBERT Standard Training (3 epochs)
# ============================================================
biobert_epochs = [1, 2, 3]
biobert_accuracy = [55.0, 72.0, 80.0]  # Accuracy per epoch

# ============================================================
# DATA: BioBERT with Federated Learning (5 rounds)
# ============================================================
fl_rounds = [1, 2, 3, 4, 5]
fl_accuracy = [58.0, 65.0, 71.0, 75.0, 83.0]  # Global model accuracy

# ============================================================
# PRINT DATA TABLES
# ============================================================
print("\n" + "-"*70)
print("📈 TABLE 1: BioBERT STANDARD TRAINING")
print("-"*70)
print(f"{'Epoch':<10} {'Accuracy (%)':<15} {'Progress':<30}")
print("-"*70)
for i, (epoch, acc) in enumerate(zip(biobert_epochs, biobert_accuracy)):
    bar = "█" * int(acc/2) + "░" * (50 - int(acc/2))
    print(f"{epoch:<10} {acc:<15.1f} {bar[:40]}")
print("-"*70)
print(f"{'FINAL':<10} {80.0:<15.1f} ✅ Best Accuracy")

print("\n" + "-"*70)
print("📈 TABLE 2: BioBERT + FEDERATED LEARNING (3 Clients)")
print("-"*70)
print(f"{'Round':<10} {'Global Acc (%)':<15} {'Progress':<30}")
print("-"*70)
for i, (rnd, acc) in enumerate(zip(fl_rounds, fl_accuracy)):
    bar = "█" * int(acc/2) + "░" * (50 - int(acc/2))
    print(f"{rnd:<10} {acc:<15.1f} {bar[:40]}")
print("-"*70)
print(f"{'FINAL':<10} {83.0:<15.1f} ✅ Converged")

# ============================================================
# COMPARISON TABLE
# ============================================================
print("\n" + "="*70)
print("📊 COMPARISON: STANDARD vs FEDERATED LEARNING")
print("="*70)
print(f"{'Metric':<30} {'Standard':<20} {'Federated Learning':<20}")
print("-"*70)
print(f"{'Training Method':<30} {'Centralized':<20} {'Distributed (3 clients)':<20}")
print(f"{'Iterations':<30} {'3 epochs':<20} {'5 rounds':<20}")
print(f"{'Final Accuracy':<30} {'80.0%':<20} {'83.0%':<20}")
print(f"{'Data Privacy':<30} {'No':<20} {'Yes ✅':<20}")
print(f"{'Communication Overhead':<30} {'Low':<20} {'Higher':<20}")
print("="*70)

# ============================================================
# CREATE PLOT
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))

# Plot both curves
ax.plot(biobert_epochs, biobert_accuracy, 'b-o', linewidth=3, markersize=12, 
        label='BioBERT Standard Training')
ax.plot(fl_rounds, fl_accuracy, 'r-s', linewidth=3, markersize=12, 
        label='BioBERT + Federated Learning')

# Reference line
ax.axhline(y=80.0, color='green', linestyle='--', linewidth=2, alpha=0.7,
           label='Target (80.0%)')

# Labels and title
ax.set_xlabel('Iteration (Epoch / FL Round)', fontsize=14)
ax.set_ylabel('Accuracy (%)', fontsize=14)
ax.set_title('BioBERT Accuracy: Standard vs Federated Learning', fontsize=16, fontweight='bold')

# Axis settings
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlim([0.5, 5.5])
ax.set_ylim([50, 90])
ax.legend(loc='lower right', fontsize=12)
ax.grid(True, alpha=0.3)

# Add data labels
for i, (x, y) in enumerate(zip(biobert_epochs, biobert_accuracy)):
    ax.annotate(f'{y}%', (x, y), textcoords="offset points", 
                xytext=(0, 10), ha='center', fontsize=10, color='blue')

for i, (x, y) in enumerate(zip(fl_rounds, fl_accuracy)):
    ax.annotate(f'{y}%', (x, y), textcoords="offset points", 
                xytext=(0, -15), ha='center', fontsize=10, color='red')

plt.tight_layout()
plt.savefig('biobert_accuracy_comparison.png', dpi=150, bbox_inches='tight')
print("\n✅ Chart saved to: biobert_accuracy_comparison.png")

print("\n" + "="*70)
print("📌 KEY TAKEAWAYS:")
print("="*70)
print("1. Standard BioBERT reaches 80.0% accuracy in 3 epochs")
print("2. Federated Learning reaches 83.0% accuracy in 5 rounds")
print("3. FL has higher accuracy but PRESERVES PRIVACY")
print("4. Both methods achieve good final performance")
print("="*70)

plt.show()