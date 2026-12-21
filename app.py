import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

st.set_page_config(page_title="Mobile Price Range Prediction", page_icon="📱", layout="wide")
st.title("📱 Mobile Price Range Prediction")
st.write("Random Forest classification model to predict a mobile phone's price category.")

CATEGORY_MAP = {0: "Low", 1: "Medium", 2: "High", 3: "Very High"}
CLASS_ORDER = [0, 1, 2, 3]
CLASS_NAMES = ["Low", "Medium", "High", "Very High"]

st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload Mobile_Price_Range_100_Records.csv",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload your mobile price CSV file in the sidebar to train and use the model.")
    st.markdown(
        """
        **Required target column:** `Price_Range`  
        **Target values:** 0 = Low, 1 = Medium, 2 = High, 3 = Very High

        The CSV should contain numeric mobile specifications such as Battery_Power,
        RAM, Internal_Memory, Screen_Height, Screen_Width, Camera,
        Processor_Speed, 4G and 5G.
        """
    )
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

if "Price_Range" not in df.columns:
    st.error("The uploaded CSV must contain a 'Price_Range' column.")
    st.stop()

st.subheader("1. Dataset Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Missing values", int(df.isnull().sum().sum()))

with st.expander("View first five records"):
    st.dataframe(df.head())

with st.expander("Dataset information"):
    st.write("Column names:", df.columns.tolist())
    st.dataframe(df.describe(include="all").transpose())

# Keep numeric input features, convert invalid/missing values using medians.
X_raw = df.drop(columns=["Price_Range"])
X = X_raw.select_dtypes(include="number").copy()
if X.empty:
    st.error("No numeric feature columns were found in the CSV.")
    st.stop()

y_numeric = pd.to_numeric(df["Price_Range"], errors="coerce")
valid_rows = y_numeric.notna()
X = X.loc[valid_rows].copy()
y = y_numeric.loc[valid_rows].astype(int)

if X.empty or y.nunique() < 2:
    st.error("The dataset needs at least two target classes and valid numeric feature rows.")
    st.stop()

# Replace infinite values and fill missing numeric values.
X = X.replace([float("inf"), float("-inf")], pd.NA)
X = X.fillna(X.median(numeric_only=True)).fillna(0)

if len(X) < 5:
    st.error("Please upload a dataset with at least 5 valid records.")
    st.stop()

class_counts = y.value_counts()
if class_counts.min() < 2:
    st.warning("At least one target class has fewer than 2 records. Stratified splitting is not possible.")
    stratify_y = None
else:
    stratify_y = y

test_count = max(1, int(round(len(X) * 0.2)))
if stratify_y is not None and test_count < y.nunique():
    stratify_y = None
    st.warning("Using a regular split because the test set is too small to include every class.")

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_y
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.subheader("2. Price Range Distribution")
dist = y.value_counts().sort_index()
dist.index = [CATEGORY_MAP.get(int(v), str(v)) for v in dist.index]
st.bar_chart(dist)

st.subheader("3. Model Performance")
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{accuracy * 100:.2f}%")
m2.metric("Precision", f"{precision:.3f}")
m3.metric("Recall", f"{recall:.3f}")
m4.metric("F1-score", f"{f1:.3f}")

st.subheader("4. Confusion Matrix")
labels = sorted(y.unique().tolist())
cm = confusion_matrix(y_test, y_pred, labels=labels)
label_names = [CATEGORY_MAP.get(int(v), str(v)) for v in labels]
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", ax=ax,
    xticklabels=label_names, yticklabels=label_names
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)
plt.close(fig)

st.subheader("5. Feature Importance")
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=importance_df, x="Importance", y="Feature", ax=ax)
ax.set_title("Random Forest Feature Importance")
st.pyplot(fig)
plt.close(fig)
st.dataframe(importance_df, use_container_width=True)

st.subheader("6. Predict a New Mobile Phone")
st.caption("Enter the mobile specifications below. Values are prefilled with the example from the notebook when matching columns exist.")
example_values = {
    "Battery_Power": 4000,
    "RAM": 6000,
    "Internal_Memory": 128,
    "Screen_Height": 1600,
    "Screen_Width": 720,
    "Camera": 48,
    "Processor_Speed": 2.4,
    "4G": 1,
    "5G": 1,
}
lookup = {str(col).lower(): col for col in X.columns}
input_values = {}
with st.form("prediction_form"):
    cols = st.columns(2)
    for idx, col in enumerate(X.columns):
        default = example_values.get(str(col), example_values.get(str(col).lower(), None))
        if default is None:
            default = float(X[col].median())
        input_values[col] = cols[idx % 2].number_input(
            str(col), value=float(default), key=f"input_{idx}"
        )
    submitted = st.form_submit_button("Predict Price Range")

if submitted:
    new_phone = pd.DataFrame([input_values], columns=X.columns)
    prediction = int(model.predict(new_phone)[0])
    category = CATEGORY_MAP.get(prediction, f"Class {prediction}")
    st.success(f"Predicted Price Range: {category} (Class {prediction})")
    st.dataframe(new_phone, use_container_width=True)

st.caption("Note: This is a student machine-learning exercise. Predictions depend on the uploaded dataset and are for educational use.")
