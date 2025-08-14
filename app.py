import streamlit as st
import pandas as pd
import joblib
import numpy as np
import sklearn
print(sklearn.__version__)

# Load model
model = joblib.load('model.pkl')

st.set_page_config(page_title="Titanic Survival Predictor")

# Load the data
data = pd.read_csv(r"E:\Year 03\Sem 02\Notes\Intelligent Systems (IS)\Sproject\data\tested.csv") 

# Sidebar navigation
st.sidebar.title("Navigation")
section = st.sidebar.radio("Go to", ["Prediction", "Dataset Preview", "Model Info"])

# Title
st.title("🚢 Titanic Survival Prediction App")
st.markdown("This app predicts whether a passenger would survive the Titanic disaster.")

# Prediction section
if section == "Prediction":
    st.header("Make a Prediction")

    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Sex", ["Male", "Female"])
    age = st.slider("Age", 0, 100, 25)
    sibsp = st.number_input("Number of Siblings/Spouses Aboard", 0, 8, 0)
    parch = st.number_input("Number of Parents/Children Aboard", 0, 6, 0)
    fare = st.number_input("Fare Paid", 0.0, 600.0, 50.0)
    embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

    # Encoding
    sex = 1 if sex == "Male" else 0
    embarked = {"C": 0, "Q": 1, "S": 2}[embarked]

    input_data = np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if st.button("Predict"):
        st.subheader("Prediction Result:")
        st.success("🎉 Survived!" if prediction == 1 else "💀 Did Not Survive")
        st.write(f"Prediction Confidence: **{probability * 100:.2f}%**")

# Dataset preview section
elif section == "Dataset Preview":
    st.header("Dataset Preview")
    data = pd.read_csv("C:/ml-deploy/tested.csv")
    st.write(data.head())

# Model info
elif section == "Model Info":
    st.header("Model Information")
    st.write("This model uses a Random Forest Classifier.")
    st.write("Features used: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked")

# If these are your feature names in the training data
feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg']

# Example input with all 8 features
input_data = [[52, 1, 0, 125, 212, 0, 1, 168]]

prediction = model.predict(input_data)[0]
