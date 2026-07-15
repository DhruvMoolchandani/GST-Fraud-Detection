# GST Fraud Detection — Multiclass Classification System

A robust three-tower ensemble pipeline designed to detect **11 distinct GST fraud typologies** using tabular, temporal, and graph-topological signals.

---

## 📌 Fraud Typologies

The system classifies invoices into the following 11 categories:

- `F1_Fake_Invoice`
- `F2_Inflated_Value`
- `F3_Circular_Trading`
- `F4_HSN_Mismatch`
- `F5_Duplicate_Invoice`
- `F6_Fake_GSTIN`
- `F7_Round_Amount`
- `F8_Excessive_Discount`
- `F9_GST_Mismatch`
- `Normal`
- `Temporal_Hit_and_Run`

---

## 🏗️ Architecture Overview

The framework follows a **three-tower ensemble architecture**, where predictions from individual models are combined using an **Attention Fusion Meta-Classifier**.

### Tower 1 — MLP (Tabular Deep Learning)
- Learns patterns from engineered invoice features.
- Uses graph-augmented tabular attributes for fraud detection.

### Tower 2 — Bi-LSTM (Temporal Model)
- Processes supplier-wise invoice sequences.
- Detects temporal fraud behaviors such as **Hit-and-Run** patterns.

### Tower 3 — GNN Proxy (Graph Model)
- Uses **XGBoost** trained on extracted graph-topological features.
- Features include:
  - PageRank
  - HITS
  - Katz Centrality
  - Betweenness Centrality
  - Clustering Coefficient
  - Other spectral graph statistics
- Designed primarily for identifying **Circular Trading** fraud.

### Attention Fusion
The final meta-classifier combines probability outputs from all three towers to produce the final fraud prediction.

---

## 📂 Repository Structure

```text
GST Fraud Detection/
│
├── shared_preprocessing.py        # Feature engineering & label encoding
├── model1_mlp.py                  # Tabular MLP
├── model3_lstm.py                 # Temporal Bi-LSTM
├── model4_gnn.py                  # Structural GNN Proxy
├── model5_attention_fusion.py     # Meta-classifier Ensemble
│
├── Dataset/                       # Raw ledger and ground truth datasets
├── outputs/                       # Saved models, logs, plots, and predictions
└── README.md
```

---

## 🚀 Execution Workflow

Run the models in the following order:

```bash
python shared_preprocessing.py
python model1_mlp.py
python model3_lstm.py
python model4_gnn.py
python model5_attention_fusion.py
```

The first three models generate probability predictions which are used as inputs to the final Attention Fusion classifier.

---

## 📊 Performance Summary

| Model | Accuracy | Primary Strength |
|--------|---------:|------------------|
| **MLP (Tabular)** | **49.63%** | Baseline tabular feature learning |
| **Bi-LSTM** | **92.13%*** | Temporal fraud pattern recognition |
| **GNN Proxy** | **85.90%** | Graph-topological fraud detection |
| **Attention Fusion** | **86.08%** | Optimized ensemble prediction |

> **Note:** Bi-LSTM accuracy is evaluated at the **sequence level**, whereas the fusion model operates at the **invoice level**.

---

## 💡 Key Design Decisions

### Graph Neural Network Proxy

Instead of training computationally expensive Graph Neural Networks, the project extracts spectral graph features and trains an XGBoost classifier.

This approach provides:

- Higher accuracy (approximately **15–20% improvement**)
- Faster training
- Lower computational requirements
- Better interpretability

---

### Data Leakage Prevention

To prevent the meta-classifier from learning artifacts introduced by synthetic samples:

- SMOTE is used only within individual base models where appropriate.
- Fusion training uses prediction probabilities generated from the **original (non-SMOTE)** training data.

---

### Temporal-to-Invoice Mapping

Since the Bi-LSTM predicts fraud at the sequence level, its outputs are converted back to invoice-level predictions using a **last-index mapping strategy**, allowing seamless integration with the other two towers.

---

## 🛠️ Dependencies

Install the required Python libraries before running the project.

```bash
pip install torch xgboost networkx scikit-learn imbalanced-learn pandas numpy matplotlib
```

---

## 📖 Project Overview

This project was developed as part of a **Bachelor of Technology Project (BTP)** focused on **GST Fraud Detection using Machine Learning, Deep Learning, and Graph Analytics**.

The proposed system combines:

- Tabular learning
- Temporal sequence modeling
- Graph-topological analysis
- Ensemble learning

to accurately identify multiple categories of GST fraud while remaining computationally efficient and scalable.