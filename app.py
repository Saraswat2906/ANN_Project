import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

# Load the trained model
model=tf.keras.models.load_model(r'model.h5')

with open(r'onehot_encoder_geo.pkl','rb') as file:
    label_encoder_geo=pickle.load(file)
with open('label_encoder.pkl','rb') as file:
    label_encoder_gender=pickle.load(file)
with open('scaler.pkl','rb') as file:
    scaler=pickle.load(file)


# Streamlit App
st.title('Customer Churn Prediction 👍')

geography=st.selectbox('Geography', label_encoder_geo.categories_[0])
gender=st.selectbox('Gender', label_encoder_gender.classes_)
age=st.slider('Age',18,92)
balance= st.number_input('Balance')
credit_score=st.number_input('Credit Score')
estimated_salary=st.number_input('Estimated Salary')
tenure= st.slider('Tenure',0,10)
num_of_products=st.slider('No. of Products',1,4)
has_cr_card=st.selectbox('Has Credit Card',[0,1])
is_active_member=st.selectbox('Is active member',[0,1])

input_data=pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts' : [num_of_products],
    'HasCrCard' : [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary' : [estimated_salary]
})

# Encoding Geography column
geo_encoded=label_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df=pd.DataFrame(geo_encoded,columns=label_encoder_geo.get_feature_names_out(['Geography'])) 
input_data=pd.concat([input_data.reset_index(drop=True),geo_encoded_df],axis=1)

# Scale Data
input_df_scaled=scaler.transform(input_data)

#Prediction
prediction=model.predict(input_df_scaled)
prediction_prob=prediction[0][0]
st.write(f'Churn Probability:{prediction_prob:.2f}')
if prediction_prob>0.5:
    st.write('Customer likely to churn')
else:
    st.write('Customer not likely to churn')