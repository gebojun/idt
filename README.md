# Ignition Delay Time Prediction

This is a comprehensive machine learning framework designed to predict fuel ignition delay times. The project integrates multiple mainstream regression algorithms and provides a complete workflow ranging from data preprocessing, automatic hyperparameter optimization, and model training, to cross-validation and result visualization. Additionally, it includes tools for Pearson correlation analysis and SHAP-based model explainability.

---

## 🌟 Key Features

* **Multi-Model Support**: Integrates 8 different regression models, covering linear models, tree-based ensembles, and deep learning architectures.
* **Auto-Tuning**: Utilizes Grid Search to automatically identify optimal hyperparameters for each model.
* **Comprehensive Evaluation**: Outputs key metrics including R², MAE, and RMSE, alongside rigorous Cross-Validation (CV) results.
* **Rich Visualization**: Automatically generates prediction comparison plots, feature importance charts, and hyperparameter optimization heatmaps.
* **Model Explainability**: Supports data correlation analysis (Pearson) and SHAP (SHapley Additive exPlanations) analysis for interpreting feature contributions.

---

## 🛠️ Models & Usage

You can run **all models** sequentially or use **independent flags** to run specific model combinations via the command line.

### 1. Running Modes

* **Run All Models**:
    ```bash
    python main.py all
    ```

* **Run Specific Models** (Example: Run only XGBoost and Random Forest):
    ```bash
    python main.py --xgb --rf
    ```

### 2. Model Flags

| Flag | Model Name | Description |
| :--- | :--- | :--- |
| `--xgb` | **XGBoost** | Efficient Gradient Boosting Decision Tree. |
| `--catboost` | **CatBoost** | Gradient boosting library with categorical feature support. |
| `--lightgbm` | **LightGBM** | Light-weight, high-efficiency Gradient Boosting Machine. |
| `--rf` | **Random Forest** | Random Forest Regressor (Ensemble method). |
| `--mlr` | **MLR** | Multiple Linear Regression (Baseline model). |
| `--svm` | **SVM** | Support Vector Machine Regressor. |
| `--tabpfn` | **TabPFN** | Pre-trained Transformer for tabular data (Default model if none specified). |
| `--ann` | **ANN** | Artificial Neural Network (Multi-Layer Perceptron). |

### 3. Analysis Tools

In addition to standard prediction, you can enable advanced analysis features using the following flags:

| Flag | Description |
| :--- | :--- |
| `--shap` | Enables SHAP explainability analysis (calculates feature contribution). <br>*(Note: If no model is specified, this defaults to running TabPFN + SHAP)*. |
| `--correlation` | Performs data correlation analysis (Generates Pearson Heatmap). |

---

## 📂 Directory Structure

```text
├── analysis/           # Analysis scripts (Correlation, SHAP)
├── config/             # Configuration files (Model params, Paths)
├── data/               # Dataset directory (Must contain dataset.csv)
├── models/             # Model wrapper classes
├── result/             # Output directory (Generated plots, Excel reports)
├── utils/              # Utilities (Data loader, Preprocessing, Visualization)
├── main.py             # Main entry point
└── README.md           # Project documentation