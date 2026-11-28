# Disease Prediction — Clinical Symptom Classification Assistant

Applied machine learning diagnostic assistant in **Python** and **Scikit-learn** that predicts candidate medical conditions from multi-symptom binary vectors using a **soft-voting probability ensemble** of **Logistic Regression** and **K-Nearest Neighbors (KNN)**, wrapped in a conversational **Streamlit** workflow.

---

## Inference Architecture (`app.py`)

```mermaid
flowchart LR
    TXT["User Symptom Input<br/>(Comma-separated text)"] --> NORM["Phrase Normalization &<br/>Binary Feature Encoding"]
    NORM --> SC["StandardScaler<br/>(scaler.pkl)"]
    SC --> LR["Logistic Regression<br/>predict_proba()"]
    SC --> KNN["KNN Classifier<br/>predict_proba()"]
    LR --> AVG["Probability Average<br/>(lr_pred + knn_pred) / 2"]
    KNN --> AVG
    AVG --> TOP["LabelEncoder Decode →<br/>Top-1 & Top-2 Conditions"]
    TOP --> REFINE["Adaptive Symptom Suggestion<br/>(Up to 6 discriminating symptoms)"]
```

### Technical Implementation

- **Dual-Model Probability Ensemble**: Loads pre-trained `logistic_model.pkl` and `knn_model.pkl` classifiers, scales binary symptom presence vectors with `scaler.pkl` (`StandardScaler`), averages class probabilities `(lr_pred + knn_pred) / 2`, and decodes disease labels via `label_encoder.pkl`.
- **Conversational Input Parsing**: Strips common conversational phrasing (e.g., `"i have"`, `"suffering from"`) and validates terms against the dataset symptom vocabulary (`selected_symptoms.pkl` / dataset columns).
- **Iterative Symptom Refinement**: Extracts symptoms associated with the top-2 predicted conditions and prompts the user with up to 6 uncollected symptoms to narrow down the final prediction when the session concludes.

---

## Repository Contents

| Artifact | Purpose |
|---|---|
| `app.py` | Streamlit conversational symptom-triage interface and ensemble inference logic |
| `logistic_model.pkl`, `knn_model.pkl` | Pre-trained Logistic Regression and KNN classifiers |
| `scaler.pkl`, `label_encoder.pkl`, `selected_symptoms.pkl` | Fitted feature scaler, target encoder, and feature list |
| `filtered_symptom_disease_dataset (3).csv` | Cleaned symptom–disease training/reference dataset |
| `dc.pdf` | Accompanying project documentation |

---

## Local Setup & Note

1. Install dependencies:
   ```bash
   pip install streamlit pandas numpy scikit-learn joblib
   ```
2. **Path configuration note**: Line 15 of `app.py` currently reads the dataset from an absolute local path (`C:/Users/kashy/Desktop/aidd/filtered_symptom_disease_dataset (3).csv`). Update that line to the relative filename `"filtered_symptom_disease_dataset (3).csv"` before running locally:
   ```bash
   streamlit run app.py
   ```
