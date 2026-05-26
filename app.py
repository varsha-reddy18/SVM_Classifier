import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="Iris Flower Classification Dashboard",
    page_icon="🌸",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================

def load_css(file_name):

    with open(file_name) as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# ======================================
# LOAD DATA
# ======================================

@st.cache_data
def load_data():

    iris = load_iris()

    df = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

    df["target"] = iris.target

    df["species"] = df["target"].map({

        0: "Setosa",
        1: "Versicolor",
        2: "Virginica"

    })

    return df

df = load_data()

# ======================================
# FEATURES & TARGET
# ======================================

X = df.drop(
    ["target", "species"],
    axis=1
)

y = df["target"]

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================
# FEATURE SCALING
# ======================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ======================================
# MODEL TRAINING
# ======================================

model = SVC(kernel="linear")

model.fit(X_train, y_train)

# ======================================
# PREDICTIONS
# ======================================

y_pred = model.predict(X_test)

# ======================================
# ACCURACY
# ======================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

# ======================================
# HEADER
# ======================================

st.markdown("""
<div class="main-header">

<h1>🌸 Iris Flower Classification Dashboard</h1>

<p>
Machine Learning Dashboard using SVM Classifier
</p>

</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR
# ======================================

st.sidebar.title("📌 Navigation")

section = st.sidebar.radio(
    "Go To",
    [
        "Dashboard",
        "Dataset Overview",
        "Visualizations",
        "Model Performance",
        "Flower Prediction"
    ]
)

# ======================================
# DASHBOARD
# ======================================

if section == "Dashboard":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📈 Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", df.shape[0])

    c2.metric("Columns", df.shape[1])

    c3.metric(
        "Classes",
        df["species"].nunique()
    )

    c4.metric(
        "Model Accuracy",
        f"{accuracy*100:.2f}%"
    )

    st.markdown('</div>', unsafe_allow_html=True)

    # ==================================
    # CORRELATION HEATMAP
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🔥 Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="Oranges",
        linewidths=1
    )

    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

    # ==================================
    # PAIRPLOT
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📊 Feature Relationships")

    pair_fig = sns.pairplot(
        df,
        hue="species"
    )

    st.pyplot(pair_fig.figure)

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# DATASET OVERVIEW
# ======================================

elif section == "Dataset Overview":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📋 Dataset Preview")

    st.dataframe(df.head(10))

    st.markdown('</div>', unsafe_allow_html=True)

    # ==================================
    # DATA INFO
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🧾 Dataset Information")

    info_df = pd.DataFrame({

        "Column": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Missing Values": df.isnull().sum().values

    })

    st.table(info_df)

    st.markdown('</div>', unsafe_allow_html=True)

    # ==================================
    # STATISTICS
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📌 Statistical Summary")

    st.dataframe(df.describe())

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# VISUALIZATIONS
# ======================================

elif section == "Visualizations":

    # ==================================
    # SPECIES COUNT
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🌸 Species Count")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.countplot(
        x=df["species"],
        palette="Oranges"
    )

    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

    # ==================================
    # SEPAL LENGTH DISTRIBUTION
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📏 Sepal Length Distribution")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        df["sepal length (cm)"],
        kde=True,
        color="orange"
    )

    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

    # ==================================
    # PETAL LENGTH VS WIDTH
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🌺 Petal Length vs Width")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(
        x=df["petal length (cm)"],
        y=df["petal width (cm)"],
        hue=df["species"]
    )

    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# MODEL PERFORMANCE
# ======================================

elif section == "Model Performance":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📈 Model Accuracy")

    st.metric(
        "Accuracy",
        f"{accuracy*100:.2f}%"
    )

    st.markdown('</div>', unsafe_allow_html=True)

    # ==================================
    # CONFUSION MATRIX
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🧩 Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Oranges"
    )

    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)

    # ==================================
    # CLASSIFICATION REPORT
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📄 Classification Report")

    report = classification_report(
        y_test,
        y_pred
    )

    st.text(report)

    st.markdown('</div>', unsafe_allow_html=True)

# ======================================
# FLOWER PREDICTION
# ======================================

elif section == "Flower Prediction":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🤖 Predict Iris Flower")

    sepal_length = st.slider(
        "Sepal Length",
        4.0,
        8.0,
        5.5
    )

    sepal_width = st.slider(
        "Sepal Width",
        2.0,
        5.0,
        3.0
    )

    petal_length = st.slider(
        "Petal Length",
        1.0,
        7.0,
        4.0
    )

    petal_width = st.slider(
        "Petal Width",
        0.1,
        3.0,
        1.0
    )

    # ==================================
    # PREDICTION
    # ==================================

    if st.button("Predict Flower 🚀"):

        input_data = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        input_data = scaler.transform(
            input_data
        )

        prediction = model.predict(
            input_data
        )[0]

        flower_names = {

            0: "🌸 Setosa",
            1: "🌺 Versicolor",
            2: "🌼 Virginica"

        }

        st.markdown(
            f"""
            <div class="prediction-box">
                Predicted Flower
                <br><br>
                {flower_names[prediction]}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)