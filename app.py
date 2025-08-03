import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE

# App title
st.set_page_config(page_title="Credit Card Fraud Detector", layout="wide")
st.title("💳 Credit Card Fraud Detection App")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv('creditcard.csv')

df = load_data()

# Sidebar Options
st.sidebar.title("Options")
if st.sidebar.checkbox("Show Raw Data"):
    st.subheader("Raw Dataset")
    st.dataframe(df.head(100))

# Data Summary
st.sidebar.markdown("### Dataset Summary")
st.sidebar.write(f"Total Transactions: {df.shape[0]}")
st.sidebar.write(f"Features: {df.shape[1]-1}")
st.sidebar.write(f"Fraud Cases: {df['Class'].sum()}")

# Scale 'Amount' column
scaler = StandardScaler()
df['scaled_amount'] = scaler.fit_transform(df[['Amount']])
df.drop(['Time', 'Amount'], axis=1, inplace=True)

# Split dataset
X = df.drop('Class', axis=1)
y = df['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# SMOTE to balance
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_res, y_res)

# Predict and Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
roc = roc_auc_score(y_test, y_prob)

st.subheader("🔍 Model Evaluation")
st.text("Classification Report:")
st.code(classification_report(y_test, y_pred))

st.text("Confusion Matrix:")
fig, ax = plt.subplots()
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', ax=ax)
st.pyplot(fig)

st.metric(label="ROC-AUC Score", value=f"{roc:.4f}")

# Upload and Predict
st.subheader("📂 Upload New Transactions (CSV) to Predict")
uploaded_file = st.file_uploader("Choose a CSV file with similar format", type="csv")

if uploaded_file:
    new_data = pd.read_csv(uploaded_file)
    
    if 'Amount' in new_data.columns:
        new_data['scaled_amount'] = scaler.transform(new_data[['Amount']])
        new_data.drop(['Time', 'Amount'], axis=1, inplace=True)

        prediction = model.predict(new_data)
        st.success(f"Prediction Complete. Fraudulent Transactions: {sum(prediction)} / {len(prediction)}")
        new_data['Prediction'] = prediction
        st.dataframe(new_data)
    else:
        st.error("CSV must include 'Amount' and 'Time' columns as in the original dataset.")
