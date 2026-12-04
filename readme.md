# Basic ANN model training
Churn Dataset csv file

Dataset->Basic Feature Engineering ->I/P layer -> Loss -> Optimisers-> Keras->Streamlit deploy

## Step 1
pip install -r requirement.txt


# Cleaned dataset, One Hot Encoded Geography, Label Encoded Gender, Scaled Features, and Saved Encoders and Scalers are ready for model training.


# Customer Churn Prediction using ANN

An end-to-end Artificial Neural Network (ANN) binary classification project built with TensorFlow/Keras to predict customer churn.

## Project Structure
* `experiment.ipynb` — Data preprocessing, feature encoding/scaling, ANN architecture design, model training, and TensorBoard logging.
* `prediction.ipynb` — Single-sample inference pipeline that loads saved preprocessors and the trained ANN model to predict churn probability.
* `requirements.txt` — Python dependencies required to run the project.

## Pipeline Overview
1. **Data Preprocessing & Splitting:** Encoded categorical variables, scaled numerical features, and split independent features (`X`) and target (`y`) into training and testing sets.
2. **ANN Architecture:** Built a `Sequential` neural network with `Dense` hidden layers.
3. **Training & Callbacks:** Compiled the model using the `Adam` optimizer (`learning_rate=0.01`) with `EarlyStopping` to prevent overfitting and `TensorBoard` logging to monitor training metrics.
4. **Inference Pipeline (`prediction.ipynb`):** Loaded the trained model and saved preprocessing artifacts, transformed a raw sample input into the expected DataFrame schema, and evaluated the predicted probability to classify whether the customer is likely to churn.

## Setup & Installation
1. Clone the repository and navigate to the project directory:
   ```bash
   git clone [https://github.com/Saraswat2906/ANN_Project.git](https://github.com/Saraswat2906/ANN_Project.git)
   cd ANN_Project

   ## 