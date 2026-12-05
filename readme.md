# Customer Churn Prediction using ANN

Binary classification of bank customer churn with a TensorFlow/Keras Artificial Neural Network, served through a Streamlit web application.

**Live Application:** [Customer Churn Predictor](https://annproject-hjx6nccxebcpbxzo5nhzcy.streamlit.app/)

---

## Overview

Customer churn is costly, and retention teams need a per-customer risk score they can act on before the customer leaves. Raw customer records contain mixed categorical and numerical fields, so they cannot be passed to a model or a non-technical user directly.

This project trains an ANN on `Churn_Modelling.csv` to output a churn probability for a single customer. Preprocessing is fitted once, serialized, and reused at inference so training and serving apply identical transformations.

The result is a deployed Streamlit app that accepts 10 customer attributes and returns a churn probability in real time. The notebooks cover training and standalone inference testing, and TensorBoard logs are produced for training diagnostics.

---

## Architecture and Workflow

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

---

## Repository Structure

```text
ANN_Project/
├── .devcontainer/
│   └── devcontainer.json          # Development container configuration
├── log/                           # TensorBoard training and validation event logs (gitignored)
├── .gitignore                     # Excludes raw dataset (*.csv) and TensorBoard logs
├── app.py                         # Streamlit web application for real-time churn inference
├── experiment.ipynb               # Data preprocessing, feature scaling, ANN training and callbacks
├── prediction.ipynb               # Standalone single-sample inference testing notebook
├── model.h5                       # Trained Keras ANN model
├── onehot_encoder_geo.pkl         # Fitted OneHotEncoder for Geography
├── label_encoder_gender.pkl       # Fitted LabelEncoder for Gender
├── scaler.pkl                     # Fitted StandardScaler for numerical feature normalization
├── requirements.txt               # Project dependencies
└── readme.md                      # Project documentation
```

---

## Implementation Details

### Data Preprocessing and Feature Engineering (`experiment.ipynb`)

- Dropped non-predictive identifier columns: `RowNumber`, `CustomerId`, `Surname`.
- Applied `LabelEncoder` to `Gender` and `OneHotEncoder` to `Geography`.
- Split features (`X`) and target (`y`) into training and test sets, then normalized with `StandardScaler`.
- Serialized the fitted transformers (`onehot_encoder_geo.pkl`, `label_encoder_gender.pkl`, `scaler.pkl`) for consistent inference.

### ANN Architecture and Training (`experiment.ipynb`)

- Built a `Sequential` network with `Dense` hidden layers and a sigmoid output layer for binary churn probability.
- Compiled with the `Adam` optimizer (`learning_rate=0.01`) and binary cross-entropy loss.
- Configured `EarlyStopping` to limit overfitting and `TensorBoard` callbacks to track training and validation metrics.
- Exported the trained model to `model.h5`.

### Standalone Inference (`prediction.ipynb`)

- Loads `model.h5` with the saved `.pkl` encoders and scaler.
- Transforms a raw sample record into a model-ready DataFrame and evaluates churn likelihood.

### Web Application (`app.py`)

- Streamlit UI that captures 10 customer attributes (see table below).
- Encodes and scales inputs in real time using the serialized `.pkl` preprocessors.
- Assembles the feature DataFrame and predicts churn probability with `model.h5`.

---

## Application Inputs

| Feature            | Type        | Control / Range      |
|--------------------|-------------|----------------------|
| `Geography`        | Categorical | `selectbox`          |
| `Gender`           | Categorical | `selectbox`          |
| `Has Credit Card`  | Binary      | `0` / `1`            |
| `Is active member` | Binary      | `0` / `1`            |
| `Age`              | Numerical   | `18-92`              |
| `Tenure`           | Numerical   | `0-10`               |
| `No. of Products`  | Numerical   | `1-4`                |
| `Balance`          | Numerical   | Free input           |
| `Credit Score`     | Numerical   | Free input           |
| `Estimated Salary` | Numerical   | Free input           |

---

## Local Setup and Installation

1. Clone the repository:

```bash
git clone https://github.com/Saraswat2906/ANN_Project.git
cd ANN_Project
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit app locally:

```bash
streamlit run app.py
```

4. (Optional) Retrain or inspect training logs:
   - Place `Churn_Modelling.csv` in the project root directory and run `experiment.ipynb`.
   - Launch TensorBoard to view training curves:

```bash
tensorboard --logdir=log
```

---

## Engineering Notes

- **Train/serve consistency:** `model.h5`, `onehot_encoder_geo.pkl`, `label_encoder_gender.pkl`, and `scaler.pkl` must come from the same training run. Replacing one without the others produces silently wrong predictions.
- **Feature order:** The input DataFrame column order at inference must match the order used in training.
- **Dataset:** `Churn_Modelling.csv` is gitignored and is not shipped with the repository. It is only required for retraining.
- **Environment:** Pin library versions in `requirements.txt` so `.pkl` and `.h5` artifacts load across environments.

---

## Known Limitations

- The model outputs a probability only. No decision threshold or cost-based cutoff is defined.
- Evaluation is limited to a single train/test split. No cross-validation or calibration is applied.
- Inputs outside the training distribution are not validated beyond the UI ranges above.

---

## Evaluation

### Model Training O/P
![alt text](image.png)

### Streamlit O/P 
![alt text](image-1.png)