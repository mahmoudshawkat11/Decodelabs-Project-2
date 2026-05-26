
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)

iris = load_iris()

df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("=" * 55)
print("        PROJECT 2: DATA CLASSIFICATION USING AI")
print("              DecodeLabs | Batch 2026")
print("=" * 55)

print("\n📊 DATASET OVERVIEW")
print(f"   Total Samples  : {df.shape[0]}")
print(f"   Total Features : {df.shape[1] - 1}")
print(f"   Classes        : {list(iris.target_names)}")

print("\n📋 First 5 Rows of Data:")
print(df.head().to_string())

print("\n📈 Class Distribution:")
print(df['species'].value_counts().to_string())

print("\n📐 Basic Statistics:")
print(df.describe().round(2).to_string())


X = iris.data   
y = iris.target   

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

print("\n" + "=" * 55)
print("PHASE 1 — SPLIT COMPLETE")
print(f"   Training samples : {X_train.shape[0]}")
print(f"   Testing samples  : {X_test.shape[0]}")


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   
X_test_scaled  = scaler.transform(X_test)        

print("\nScaling applied: Mean=0, Variance=1")
print(f"   Train mean (after scaling): {X_train_scaled.mean():.4f}")
print(f"   Test  mean (after scaling): {X_test_scaled.mean():.4f}")

print("\n" + "=" * 55)
print("PHASE 2 — FINDING OPTIMAL K")

error_rates = []
k_range = range(1, 31)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    preds = knn.predict(X_test_scaled)
    error_rates.append(1 - accuracy_score(y_test, preds))

optimal_k = k_range[error_rates.index(min(error_rates))]
print(f"   Optimal K found : {optimal_k}")

model = KNeighborsClassifier(n_neighbors=optimal_k)

model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)

print(f"\nModel trained with K={optimal_k}")
print("Predictions generated on test set.")

print("\n" + "=" * 55)
print("PHASE 3 — OUTPUT VALIDATION")

accuracy = accuracy_score(y_test, predictions)
print(f"\n✅ Accuracy  : {accuracy * 100:.2f}%")

f1 = f1_score(y_test, predictions, average='weighted')
print(f"✅ F1 Score  : {f1:.4f}")

print("\n📋 Classification Report:")
print(classification_report(y_test, predictions,
                             target_names=iris.target_names))

cm = confusion_matrix(y_test, predictions)
print("🔢 Confusion Matrix:")
print(cm)


fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Project 2: Data Classification Using AI | DecodeLabs",
             fontsize=14, fontweight='bold')

axes[0].plot(k_range, error_rates, color='navy', marker='o',
             markerfacecolor='orange', markersize=8, linewidth=2)
axes[0].axvline(x=optimal_k, color='red', linestyle='--',
                label=f'Optimal K={optimal_k}')
axes[0].set_title('Elbow Method: K vs Error Rate', fontweight='bold')
axes[0].set_xlabel('K Value')
axes[0].set_ylabel('Error Rate')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names,
            ax=axes[1],
            linewidths=0.5)
axes[1].set_title('Confusion Matrix', fontweight='bold')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')


colors = ['#e74c3c', '#3498db', '#2ecc71']
for i, species in enumerate(iris.target_names):
    mask = iris.target == i
    axes[2].scatter(iris.data[mask, 2],  
                    iris.data[mask, 3],   
                    label=species,
                    color=colors[i],
                    alpha=0.7,
                    edgecolors='black',
                    linewidth=0.5)
axes[2].set_title('Feature Space: Petal Length vs Width',
                  fontweight='bold')
axes[2].set_xlabel('Petal Length (cm)')
axes[2].set_ylabel('Petal Width (cm)')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('project2_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "=" * 55)
print("✅ Project 2 Complete!")
print("   Chart saved as: project2_results.png")
print("=" * 55)