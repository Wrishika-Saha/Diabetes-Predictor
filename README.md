# 🩺 Diabetes-GWO-ML-System

**A production-style machine learning system for diabetes risk prediction, powered by
Grey Wolf Optimization (GWO) hyperparameter tuning across eight classifiers.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> Originally prototyped as a research notebook, refactored here into a clean,
> modular, testable Python package with a training pipeline, an evaluation
> suite, and a Streamlit web app — ready to run, extend, or deploy.

---

## 📌 Project Overview

Diabetes-GWO-ML-System predicts a patient's diabetes risk from routine
clinical vitals (age, BMI, blood pressure, glucose, family history, etc.).
It trains and compares **eight different classifiers** — three of them
custom, from-scratch implementations — and uses the **Grey Wolf Optimizer**,
a nature-inspired metaheuristic, to automatically tune each model's
hyperparameters instead of relying on manual tuning or exhaustive grid search.

The best-performing model is persisted to disk and served through a
Streamlit web app where a user can enter patient data and get an instant
prediction with a probability score and confidence level.

## ✨ Features

- 🔁 **End-to-end pipeline**: raw CSV → cleaned data → balanced classes → trained model → saved artifacts
- 🧠 **8 models compared**: Fuzzy KNN, Rotation Forest, Fuzzy Random Forest, Extra Trees, Gradient Boosting, LightGBM, XGBoost, CatBoost
- 🐺 **Grey Wolf Optimization**: custom implementation used to tune each model's hyperparameters
- ⚖️ **Custom SMOTE-Tomek**: from-scratch oversampling + cleaning to fix severe class imbalance
- 📊 **Full evaluation suite**: accuracy/precision/recall/F1 comparisons, ROC curves, confusion matrix, feature importance, correlation heatmap, class distribution
- 🌐 **Streamlit app**: sidebar navigation, prediction form, risk gauge, live performance dashboard, session prediction history
- 🧱 **Clean architecture**: OOP-based, documented, reusable modules under `src/`
- 💾 **Model persistence**: best model + scaler + encoders saved via Joblib

## 🛠️ Technologies Used

| Category            | Tools                                                |
|---------------------|-------------------------------------------------------|
| Language            | Python 3.10+                                          |
| ML / Data           | scikit-learn, XGBoost, LightGBM, CatBoost, NumPy, Pandas |
| Optimization        | Custom Grey Wolf Optimizer (metaheuristic)             |
| Web App             | Streamlit, Plotly                                     |
| Visualization       | Matplotlib, Plotly                                    |
| Model Persistence   | Joblib                                                |

## 📂 Project Structure

```
Diabetes-GWO-ML-System/
│
├── data/
│   └── README.md                 # dataset schema & how to obtain it
│
├── notebooks/
│   └── All8Models_GWO_diabetes_research.ipynb   # original research notebook
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py              # DataPreprocessor: cleaning, encoding, scaling
│   ├── balancing.py                # custom SMOTE-Tomek class balancer
│   ├── feature_selection.py       # GreyWolfOptimizer (hyperparameter search)
│   ├── models.py                   # custom classifiers + 8-model registry
│   ├── train.py                    # orchestrates the full training pipeline
│   ├── evaluate.py                 # generates all visualizations
│   ├── predict.py                  # PredictionService for inference
│   └── utils.py                    # config, logging, I/O helpers
│
├── saved_models/                  # best_model.pkl, scaler.pkl, metrics.json (generated)
├── screenshots/                   # generated charts + UI screenshots
├── app.py                         # Streamlit web application
├── requirements.txt
├── README.md
└── LICENSE
```

## 📊 Dataset Description

The pipeline expects a clinical diabetes dataset with **14 features** and one
binary target column (`diabetic`: `Yes`/`No`). See [`data/README.md`](data/README.md)
for the full column schema. The dataset used during development had:

- **5,288 records**, 14 features
- Severe class imbalance: **4,946 "No"** vs **342 "Yes"** (~93.5% / 6.5%)

The dataset itself is not bundled with this repository — see `data/README.md`
for how to source and place it.

## 🧪 Model Training Pipeline

1. **Load** the raw CSV (`src/preprocess.py`)
2. **Encode** categorical columns (`gender`, target) with `LabelEncoder`
3. **Impute** missing values with column means
4. **Cap outliers** using the IQR rule
5. **Scale** all features to `[0, 1]` with `MinMaxScaler`
6. **Balance classes** with a from-scratch SMOTE-Tomek implementation (`src/balancing.py`)
7. **Split** into train/test (80/20, stratified)
8. **Train baselines**: all 8 models with default hyperparameters
9. **Optimize with GWO**: each model's hyperparameters tuned by a 10-wolf, 20-iteration search (`src/feature_selection.py`)
10. **Evaluate**: accuracy, precision, recall, F1, ROC-AUC on the held-out test set
11. **Persist**: best model + scaler + encoders + full metrics saved to `saved_models/`

Run it with:

```bash
python -m src.train                 # full run (10 wolves x 20 iterations per model)
python -m src.train --quick         # fast smoke test (3 wolves x 3 iterations)
python -m src.evaluate              # regenerate all charts from saved metrics
```

## 🚀 Installation

```bash
git clone https://github.com/<your-username>/Diabetes-GWO-ML-System.git
cd Diabetes-GWO-ML-System

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Place your dataset at `data/diabetes_dataset.csv` (see `data/README.md`),
then:

```bash
python -m src.train
python -m src.evaluate
streamlit run app.py
```

## 📈 Performance Comparison

Results below are from the original research run (5,288-record dataset,
10 wolves × 20 iterations). Your numbers will vary slightly depending on
the dataset and GWO random seed.

| Model                | Baseline Acc | GWO Acc | Δ Accuracy | Precision | Recall | F1-Score |
|-----------------------|:---:|:---:|:---:|:---:|:---:|:---:|
| Fuzzy KNN             | 0.8786 | 0.9019 | ▲ 0.0233 | 0.8437 | 0.9980 | 0.9144 |
| Rotation Forest       | 0.9624 | 0.9666 | ▲ 0.0042 | 0.9540 | 0.9838 | 0.9687 |
| Fuzzy Random Forest   | 0.9618 | 0.9571 | ▼ 0.0047 | 0.9426 | 0.9778 | 0.9598 |
| Extra Trees           | 0.9650 | 0.9597 | ▼ 0.0053 | 0.9446 | 0.9808 | 0.9623 |
| Gradient Boosting     | 0.9130 | 0.9671 | ▲ 0.0541 | 0.9659 | 0.9717 | 0.9688 |
| LightGBM              | 0.9602 | 0.9698 | ▲ 0.0095 | 0.9670 | 0.9758 | 0.9713 |
| XGBoost               | 0.9597 | 0.9682 | ▲ 0.0085 | 0.9650 | 0.9747 | 0.9698 |
| **CatBoost** 🏆       | 0.9406 | **0.9724** | ▲ 0.0318 | 0.9589 | 0.9899 | **0.9742** |

**Best model: CatBoost (GWO-optimised)** — 97.24% test accuracy, 0.9742 F1-score.

GWO-selected hyperparameters for CatBoost: `iterations=200, learning_rate=0.249, depth=10`.

## 🖼️ Screenshots

> Run `python -m src.evaluate` and `streamlit run app.py` to generate these,
> then drop the images into `screenshots/` and reference them here, e.g.:

| Prediction Page | Performance Dashboard |
|---|---|
| ![predict](screenshots/app_predict_page.png) | ![performance](screenshots/app_performance_page.png) |

| Accuracy Comparison | ROC Curves | Confusion Matrix |
|---|---|---|
| ![acc](screenshots/accuracy_comparison.png) | ![roc](screenshots/roc_curves_all_models.png) | ![cm](screenshots/confusion_matrix_best_model.png) |

## 🔮 Making Predictions Programmatically

```python
from src.predict import PredictionService

service = PredictionService()
result = service.predict_one({
    "age": 55, "gender": "Female", "pulse_rate": 78,
    "systolic_bp": 145, "diastolic_bp": 92, "glucose": 11.2,
    "height": 1.60, "weight": 82, "bmi": 32.0,
    "family_diabetes": 1, "hypertensive": 1,
    "family_hypertension": 0, "cardiovascular_disease": 0, "stroke": 0,
})
print(result)
# {'predicted_class': 'Yes', 'probability_positive': 0.93, 'confidence': 0.93, ...}
```

Or from the command line:

```bash
python -m src.predict --json '{"age": 55, "gender": "Female", ...}'
```

## 🔭 Future Improvements

- [ ] Swap the custom SMOTE-Tomek for `imbalanced-learn` behind a feature flag, for cross-validation
- [ ] Add SHAP/LIME explainability tab directly inside the Streamlit app
- [ ] Containerize with Docker + docker-compose for one-command deployment
- [ ] Add unit tests (pytest) for `preprocess`, `balancing`, and `feature_selection`
- [ ] Track experiments with MLflow instead of a flat `metrics.json`
- [ ] Add a REST API (FastAPI) alongside the Streamlit UI for programmatic access
- [ ] Multi-class risk staging (e.g. low / medium / high) instead of binary classification

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

*Built as a machine learning portfolio project — feel free to fork, extend, and use it as a
template for your own optimizer-driven ML pipelines.*
