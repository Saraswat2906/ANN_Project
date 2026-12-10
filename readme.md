# ANN Project: Customer Churn Classification and Salary Regression

Two TensorFlow/Keras Artificial Neural Networks trained on the bank customer dataset `Churn_Modelling.csv`. The classifier predicts churn probability and is deployed on Streamlit Community Cloud. The regressor predicts `EstimatedSalary` and runs locally.

**Live Application (Churn Classifier):** [Customer Churn Predictor](https://annproject-hjx6nccxebcpbxzo5nhzcy.streamlit.app/)
**Live Application (Salary Regression):** [Salary Predictor](https://annproject-2quhezivu4bghe5xz9ateu.streamlit.app/)

---

## Overview

Retention teams need a per-customer churn risk score they can act on before the customer leaves. Raw customer records mix categorical and numerical fields, so they cannot be passed to a model or a non-technical user directly.

This project trains an ANN classifier on `Churn_Modelling.csv` to output a churn probability for a single customer. Preprocessing is fitted once, serialized, and reused at inference so training and serving apply the same transformations.

The result is a deployed Streamlit app that accepts 10 customer attributes and returns a churn probability in real time. A second ANN solves a regression task on the same data, predicting `EstimatedSalary` with its own serialized preprocessors and Streamlit app.

---

## Architecture and Workflow

### Classification (Churn)

```text
Churn_Modelling.csv -> Feature Engineering (Label Encoding + One-Hot Encoding + StandardScaler)
                            |
                            |--> Serialized Artifacts (.pkl)
                            v
                     Sequential ANN (Dense layers, Adam lr=0.01, EarlyStopping)
                            |
                            |--> TensorBoard Logs (log/)
                            |--> Trained Model (model.h5)
                            v
                     Streamlit Web App (app.py) -> Streamlit Community Cloud
```

### Regression (Estimated Salary)

```text
Churn_Modelling.csv -> Feature Engineering (Label Encoding + One-Hot Encoding + StandardScaler)
                            |
                            |--> Serialized Artifacts (*_reg.pkl)
                            v
                     Sequential ANN (Dense 64 -> Dense 32 -> Dense 1, Adam, MAE loss, EarlyStopping)
                            |
                            |--> TensorBoard Logs (logs_reg/fit)
                            |--> Trained Model (regression_model.h5)
                            v
                     Streamlit Web App (app_regression.py), local
```

---

## Repository Structure

```text
ANN_Project/
├── .devcontainer/
│   └── devcontainer.json          # Development container configuration
├── log/                           # TensorBoard logs for the classifier (gitignored)
├── logs_reg/                      # TensorBoard logs for the regressor
├── .gitignore                     # Excludes raw dataset (*.csv) and TensorBoard logs
├── app.py                         # Streamlit app for real-time churn inference
├── app_regression.py              # Streamlit app for estimated salary prediction
├── experiment.ipynb               # Classifier: preprocessing, scaling, ANN training and callbacks
├── prediction.ipynb               # Classifier: standalone single-sample inference testing
├── regression.ipynb               # Regressor: preprocessing, scaling, ANN training and callbacks
├── model.h5                       # Trained churn classification model
├── regression_model.h5            # Trained salary regression model
├── onehot_encoder_geo.pkl         # Classifier: fitted OneHotEncoder for Geography
├── label_encoder_gender.pkl       # Classifier: fitted LabelEncoder for Gender
├── scaler.pkl                     # Classifier: fitted StandardScaler
├── onehot_encoder_geo_reg.pkl     # Regressor: fitted OneHotEncoder for Geography
├── label_encoder_reg.pkl          # Regressor: fitted LabelEncoder for Gender
├── scaler_reg.pkl                 # Regressor: fitted StandardScaler
├── requirements.txt               # Project dependencies
└── readme.md                      # Project documentation
```

---

## Implementation Details

### Classifier: Preprocessing and Feature Engineering (`experiment.ipynb`)

- Dropped non-predictive identifier columns: `RowNumber`, `CustomerId`, `Surname`.
- Applied `LabelEncoder` to `Gender` and `OneHotEncoder` to `Geography`.
- Split features (`X`) and target (`y`) into training and test sets, then normalized with `StandardScaler`.
- Serialized the fitted transformers (`onehot_encoder_geo.pkl`, `label_encoder_gender.pkl`, `scaler.pkl`) for consistent inference.

### Classifier: ANN Architecture and Training (`experiment.ipynb`)

- Built a `Sequential` network with `Dense` hidden layers and a sigmoid output layer for binary churn probability.
- Compiled with the `Adam` optimizer (`learning_rate=0.01`) and binary cross-entropy loss.
- Configured `EarlyStopping` to limit overfitting and `TensorBoard` callbacks to track training and validation metrics.
- Exported the trained model to `model.h5`.

### Classifier: Standalone Inference (`prediction.ipynb`)

- Loads `model.h5` with the saved `.pkl` encoders and scaler.
- Transforms a raw sample record into a model-ready DataFrame and evaluates churn likelihood.

### Classifier: Web Application (`app.py`)

- Streamlit UI that captures 10 customer attributes (see Application Inputs).
- Encodes and scales inputs in real time using the serialized `.pkl` preprocessors.
- Assembles the feature DataFrame and predicts churn probability with `model.h5`.

### Regressor: Preprocessing and Feature Engineering (`regression.ipynb`)

- Dropped `RowNumber`, `CustomerId`, `Surname`.
- Applied `LabelEncoder` to `Gender` and `OneHotEncoder(handle_unknown='ignore')` to `Geography`, then concatenated the encoded columns back into the feature set.
- Set `EstimatedSalary` as the target `y`. All remaining columns, including `Exited`, form `X`.
- Split 80/20 with `random_state=42` and fitted `StandardScaler` on the training split.
- Serialized the transformers as `label_encoder_reg.pkl`, `onehot_encoder_geo_reg.pkl`, `scaler_reg.pkl`.

### Regressor: ANN Architecture and Training (`regression.ipynb`)

- `Sequential` network: `Dense(64, relu)`, `Dense(32, relu)`, `Dense(1)` with no output activation.
- Compiled with `adam`, loss `mean_absolute_error`, metric `mae`.
- `EarlyStopping` monitors `val_loss` with `patience=10` and `restore_best_weights=True`. Training runs up to 300 epochs.
- `TensorBoard` logs to `logs_reg/fit/<timestamp>` with `histogram_freq=1`.
- Evaluated test MAE and exported the model to `regression_model.h5`.

### Regressor: Web Application (`app_regression.py`)

- Streamlit UI that captures 10 attributes (see Application Inputs).
- Encodes Gender and Geography, assembles the feature DataFrame, scales it with `scaler_reg.pkl`, and predicts salary with `regression_model.h5`.
- Displays the prediction in dollars.

---

## Application Inputs

### Churn Classifier (`app.py`)

| Feature            | Type        | Control / Range |
|--------------------|-------------|-----------------|
| `Geography`        | Categorical | `selectbox`     |
| `Gender`           | Categorical | `selectbox`     |
| `Has Credit Card`  | Binary      | `0` / `1`       |
| `Is active member` | Binary      | `0` / `1`       |
| `Age`              | Numerical   | `18-92`         |
| `Tenure`           | Numerical   | `0-10`          |
| `No. of Products`  | Numerical   | `1-4`           |
| `Balance`          | Numerical   | Free input      |
| `Credit Score`     | Numerical   | Free input      |
| `Estimated Salary` | Numerical   | Free input      |

### Salary Regressor (`app_regression.py`)

| Feature            | Type        | Control / Range |
|--------------------|-------------|-----------------|
| `Geography`        | Categorical | `selectbox`     |
| `Gender`           | Categorical | `selectbox`     |
| `Exited`           | Binary      | `0` / `1`       |
| `Has Credit Card`  | Binary      | `0` / `1`       |
| `Is active member` | Binary      | `0` / `1`       |
| `Age`              | Numerical   | `18-92`         |
| `Tenure`           | Numerical   | `0-10`          |
| `No. of Products`  | Numerical   | `1-4`           |
| `Balance`          | Numerical   | Free input      |
| `Credit Score`     | Numerical   | Free input      |

---

## Local Setup and Installation

1. Clone the repository:

```bash
git clone https://github.com/Saraswat2906/bank-churn-ann.git
cd bank-churn-ann
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the churn classifier app locally:

```bash
streamlit run app.py
```

4. Run the salary regression app locally:

```bash
streamlit run app_regression.py
```

5. (Optional) Retrain or inspect training logs:
   - Place `Churn_Modelling.csv` in the project root directory.
   - Run `experiment.ipynb` for the classifier or `regression.ipynb` for the regressor.
   - Launch TensorBoard for the relevant logs:

```bash
tensorboard --logdir=log
tensorboard --logdir logs_reg/fit
```

---

## Engineering Notes

- **Train/serve consistency:** Each model must be used with the artifacts from its own training run. Classifier: `model.h5`, `onehot_encoder_geo.pkl`, `label_encoder_gender.pkl`, `scaler.pkl`. Regressor: `regression_model.h5`, `onehot_encoder_geo_reg.pkl`, `label_encoder_reg.pkl`, `scaler_reg.pkl`. Mixing artifacts produces silently wrong predictions.
- **Feature order:** The inference DataFrame column order must match training. For the regressor the order is the base columns followed by the one-hot `Geography` columns.
- **Dataset:** `Churn_Modelling.csv` is gitignored and not shipped with the repository. It is only required for retraining.
- **Environment:** Pin library versions in `requirements.txt` so `.pkl` and `.h5` artifacts load across environments.

---

## Known Limitations

- The classifier outputs a probability only. No decision threshold or cost-based cutoff is defined.
- Evaluation uses a single train/test split. No cross-validation or calibration is applied.
- The test split also serves as validation data for `EarlyStopping` in both notebooks, so reported test metrics are optimistic.
- The regressor is trained on `X_train` and `y_train` (unscaled), while `app_regression.py` applies `scaler_reg.pkl` at inference. This mismatch degrades predictions until training is switched to `X_train_scaled`.
- The regressor takes `Exited` as an input feature, which would not be known at salary-prediction time in a real workflow.
- Inputs outside the training distribution are not validated beyond the UI ranges above.

---

## Evaluation

### Churn Classifier

#### Model Training Output
![Classifier training output](image.png)

#### Streamlit Output
![Classifier Streamlit output](image-1.png)

### Salary Regressor

#### Model Training output
![Regression training output](image-2.png)

#### Streamlit Regression output
![Stream regression Output](image-3.png)

### Process Flow diagram
![Process Flow](image-4.png)