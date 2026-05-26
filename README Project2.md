# 🌸 Project 2 — Data Classification Using AI

> **DecodeLabs Industrial Training Kit** | Batch 2026  
> Powered by [DecodeLabs](http://www.decodelabs.tech) · Greater Lucknow, India

---

## 📌 Overview

| Field          | Details                                                       |
|----------------|---------------------------------------------------------------|
| **Project**    | Project 2 — Data Classification Using AI                     |
| **Goal**       | Build a classification model using a small dataset            |
| **Phase**      | Predictive — Supervised Learning                              |
| **Key Skills** | Data handling, supervised learning basics, model training     |
| **Dataset**    | Iris — built into scikit-learn, no download needed            |
| **Algorithm**  | K-Nearest Neighbors (KNN)                                     |
| **Language**   | Python 3.8+                                                   |

---

## 📁 File Structure

```
project2_classification/
│
├── project2_classification.py   # Main script — run this
└── project2_results.png         # Auto-generated chart (created on run)
```

---

## ⚙️ Setup & Installation

Install all required libraries with one command:

```bash
pip install scikit-learn pandas matplotlib seaborn numpy
```

---

## 🌱 The Dataset — Iris Benchmark

The Iris dataset is **built directly into scikit-learn** — no CSV, no download, no external link needed.

```python
from sklearn.datasets import load_iris
iris = load_iris()
```

| Property      | Value                                              |
|---------------|----------------------------------------------------|
| Total Samples | 150 (balanced — 50 per class)                      |
| Features      | 4 (sepal length, sepal width, petal length, petal width) |
| Classes       | 3 (Setosa, Versicolor, Virginica)                  |
| Source        | `sklearn.datasets.load_iris()` — built-in          |

---

## 🚀 How to Run

```bash
python project2_classification.py
```

**Expected terminal output:**

```
=======================================================
        PROJECT 2: DATA CLASSIFICATION USING AI
              DecodeLabs | Batch 2026
=======================================================

📊 DATASET OVERVIEW
   Total Samples  : 150
   Total Features : 4
   Classes        : ['setosa', 'versicolor', 'virginica']

PHASE 1 — SPLIT COMPLETE
   Training samples : 120
   Testing samples  : 30

PHASE 2 — FINDING OPTIMAL K
   Optimal K found : 5

PHASE 3 — OUTPUT VALIDATION

✅ Accuracy  : 96.67%
✅ F1 Score  : 0.9667

📋 Classification Report:
              precision    recall  f1-score
   setosa        1.00      1.00      1.00
   versicolor    0.92      1.00      0.96
   virginica     1.00      0.90      0.95

✅ Project 2 Complete!
   Chart saved as: project2_results.png
```

A **3-panel chart** is also saved automatically as `project2_results.png`:
- Panel 1 — Elbow curve (K vs Error Rate)
- Panel 2 — Confusion Matrix heatmap
- Panel 3 — Feature scatter plot (Petal Length vs Petal Width)

---

## 🔵 The Full Pipeline (IPO Framework)

```
INPUT
  ├── Load Iris dataset      →  150 samples × 4 features
  └── StandardScaler         →  Normalize (mean=0, variance=1)
            ↓
PROCESS
  ├── Train-Test Split       →  80% train / 20% test
  ├── Elbow Method           →  Find optimal K (K=1 to 30)
  └── KNeighborsClassifier   →  Train on scaled training data
            ↓
OUTPUT
  ├── Accuracy Score
  ├── F1 Score (weighted)
  ├── Classification Report  →  Precision, Recall, F1 per class
  └── Confusion Matrix       →  TP, FP, FN, TN heatmap
```

---

## 📋 Project Requirements Checklist

| Requirement                 | Implementation                                  | Status |
|-----------------------------|-------------------------------------------------|--------|
| Load and understand dataset | `load_iris()` + DataFrame display & `.describe()` | ✅   |
| Feature scaling             | `StandardScaler` — fit on train data only       | ✅     |
| Train-test split            | `train_test_split(test_size=0.2, shuffle=True)` | ✅     |
| Classification algorithm    | `KNeighborsClassifier(n_neighbors=K)`           | ✅     |
| Find optimal K              | Elbow method — K=1 to 30, lowest error rate     | ✅     |
| Confusion matrix            | `confusion_matrix()` + seaborn heatmap          | ✅     |
| F1 Score                    | `f1_score(average='weighted')`                  | ✅     |

---

## 💡 Key Concepts Explained

### 1. Feature Scaling — Why It's Mandatory for KNN

KNN measures the **Euclidean distance** between data points to find nearest neighbors. Without scaling, a feature with large values (e.g., 0–1000) would completely overpower a feature with small values (e.g., 0–1), making the model biased.

`StandardScaler` fixes this:
```
scaled_value = (original_value - mean) / standard_deviation
→ Result: mean = 0, variance = 1 for every feature
```

> ⚠️ **Critical rule:** Always `fit_transform` on training data, then only `transform` on test data. Fitting the scaler on test data = **data leakage** = invalid model.

---

### 2. Train-Test Split — Why You Can't Test on Training Data

If you train and test on the same data, the model has already "seen the answers" — like giving a student the exam paper to study from. The 80/20 split keeps 20% of data completely hidden during training so you can measure real generalization.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
```

`shuffle=True` randomizes the data before splitting to remove order bias.

---

### 3. KNN Algorithm — How It Works

K-Nearest Neighbors classifies a new data point by finding the **K most similar points** in the training data (by distance) and taking a **majority vote**.

```
New flower measurements → Find 5 nearest neighbors in training set
→ 4 are Setosa, 1 is Versicolor
→ Majority vote: SETOSA ✅
```

| K Value    | Problem          | Effect              |
|------------|------------------|---------------------|
| K = 1      | Overfitting      | Memorizes noise ❌  |
| K = optimal| Balanced         | Best results ✅     |
| K = 100    | Underfitting     | Too generic ❌      |

---

### 4. Confusion Matrix — Reading the Results

```
                    Predicted
                Setosa  Versicolor  Virginica
Actual Setosa  [  10        0           0   ]   ← All correct
    Versicolor [   0        9           1   ]   ← 1 mistake
    Virginica  [   0        0          10   ]   ← All correct
```

- **Diagonal values** = correct predictions (higher is better)
- **Off-diagonal values** = errors (which class got confused with which)
- **TP** = True Positive, **FP** = False Positive, **FN** = False Negative, **TN** = True Negative

---

### 5. F1 Score vs Accuracy — Why F1 is More Reliable

| Metric   | Problem                                                | Use When              |
|----------|--------------------------------------------------------|-----------------------|
| Accuracy | Misleading on imbalanced data ("Accuracy Mirage")      | Balanced datasets only|
| F1 Score | Balances Precision (trustworthiness) and Recall (coverage) | Always ✅         |

```
Precision = TP / (TP + FP)   →  "How trustworthy are my predictions?"
Recall    = TP / (TP + FN)   →  "How many real cases did I catch?"
F1        = 2 × (Precision × Recall) / (Precision + Recall)
```

---

## 📦 Libraries Used

| Library        | Purpose                                          |
|----------------|--------------------------------------------------|
| `scikit-learn` | Dataset, scaler, KNN model, all metrics          |
| `pandas`       | Load data into DataFrame for exploration         |
| `numpy`        | Numerical operations                             |
| `matplotlib`   | Plotting charts                                  |
| `seaborn`      | Confusion matrix heatmap                         |

---

## 🏢 Organization

**DecodeLabs**  
📞 +91 89330 06408  
✉️ decodelabs.tech@gmail.com  
🌐 [www.decodelabs.tech](http://www.decodelabs.tech)  
📍 Greater Lucknow, India

---

*"We do not write the rules. We provide history, and the machine derives the logic."*  
*— DecodeLabs, Project 2 Brief*
