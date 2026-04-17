# ==============================
# Customer Churn Prediction App
# Run: streamlit run app.py
# ==============================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==============================
# Load Dataset
# ==============================
@st.cache_data
def load_data():
    data = pd.read_csv("dataset/train.csv")
    data = data.drop("CustomerID", axis=1)
    return data

data = load_data()

# ==============================
# Split Features & Target
# ==============================
X = data.drop("Churn", axis=1)
y = data["Churn"]

categorical = X.select_dtypes(include="object").columns
numeric = X.select_dtypes(include=np.number).columns

# ==============================
# Preprocessing Pipeline
# ==============================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical)
    ]
)

# ==============================
# Model Pipeline
# ==============================
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced"))
])

# ==============================
# Train Model
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

# ==============================
# Streamlit UI
# ==============================
st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

st.title("📊 Customer Churn Prediction")
st.write("Enter customer details to predict churn probability.")

# ==============================
# Sidebar Text Inputs
# ==============================
st.sidebar.header("Customer Details")

def user_input():
    input_dict = {}

    for col in X.columns:

        if col in categorical:
            input_dict[col] = st.sidebar.text_input(
                col,
                value=str(data[col].mode()[0])
            )
        else:
            input_dict[col] = st.sidebar.text_input(
                col,
                value=str(round(data[col].mean(), 2))
            )

    # Convert numeric
    for col in numeric:
        input_dict[col] = float(input_dict[col])

    return pd.DataFrame([input_dict])

input_df = user_input()

# ==============================
# Prediction
# ==============================
st.subheader("Prediction")

if st.button("Predict Churn"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.error(f"⚠️ Customer Likely to Churn")
        st.write(f"Probability: {prob:.2%}")
    else:
        st.success(f"✅ Customer Will Stay")
        st.write(f"Probability: {prob:.2%}")

# ==============================
# Data Visualization
# ==============================
st.subheader("Data Visualization")

col1, col2 = st.columns(2)

with col1:
    fig = px.histogram(data, x="Churn", title="Churn Distribution")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    if len(numeric) >= 2:
        fig = px.scatter(
            data,
            x=numeric[0],
            y=numeric[1],
            color="Churn",
            title="Feature Relationship"
        )
        st.plotly_chart(fig, use_container_width=True)

# ==============================
# Model Performance
# ==============================
st.subheader("Model Performance")

st.write(f"Accuracy: {accuracy:.4f}")

cm_df = pd.DataFrame(
    cm,
    index=["No Churn", "Churn"],
    columns=["No Churn", "Churn"]
)

fig_cm = px.imshow(cm_df, text_auto=True, title="Confusion Matrix")
st.plotly_chart(fig_cm)

st.subheader("Classification Report")
st.dataframe(pd.DataFrame(report).transpose())

# ==============================
# Feature Importance
# ==============================
st.subheader("Feature Importance")

feature_names = model.named_steps["preprocessor"].get_feature_names_out()
coefficients = model.named_steps["classifier"].coef_[0]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": np.abs(coefficients)
}).sort_values(by="Importance", ascending=False)

fig = px.bar(
    importance.head(10),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top Important Features"
)

st.plotly_chart(fig)