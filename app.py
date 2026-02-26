import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Student Performance ML App")

st.title("🎓 Student Performance Prediction System")

# ---------------- TRAIN MODEL ----------------

st.header("Upload Training Dataset (WITH final_result)")

train_file = st.file_uploader("Upload Training CSV", type=["csv"])

if train_file is not None:

    df_train = pd.read_csv(train_file)
    st.write("Training Data Preview:")
    st.write(df_train.head())

    target_column = st.selectbox("Select Target Column", df_train.columns)

    if st.button("Train Model"):

        X = df_train.drop(columns=[target_column])
        y = df_train[target_column]

        X = pd.get_dummies(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        log_model = LogisticRegression(max_iter=1000)
        log_model.fit(X_train, y_train)
        log_acc = accuracy_score(y_test, log_model.predict(X_test))

        rf_model = RandomForestClassifier()
        rf_model.fit(X_train, y_train)
        rf_acc = accuracy_score(y_test, rf_model.predict(X_test))

        if rf_acc > log_acc:
            st.session_state.model = rf_model
            st.success(f"Random Forest Selected (Accuracy: {rf_acc:.2f})")
        else:
            st.session_state.model = log_model
            st.success(f"Logistic Regression Selected (Accuracy: {log_acc:.2f})")

        st.session_state.columns = X.columns
        st.success("Model Trained Successfully ✅")


# ---------------- PREDICTION SECTION ----------------

if "model" in st.session_state:

    st.header("Choose Prediction Type")

    prediction_type = st.radio(
        "Select Prediction Mode",
        ("Bulk Prediction (Upload CSV)", "Individual Prediction")
    )

    # ---------------- BULK ----------------

    if prediction_type == "Bulk Prediction (Upload CSV)":

        test_file = st.file_uploader("Upload New CSV (WITHOUT final_result)", type=["csv"], key="bulk")

        if test_file is not None:

            df_test = pd.read_csv(test_file)

            df_test_processed = pd.get_dummies(df_test)

            df_test_processed = df_test_processed.reindex(
                columns=st.session_state.columns,
                fill_value=0
            )

            predictions = st.session_state.model.predict(df_test_processed)

            # Convert binary to Pass/Fail
            result_labels = ["PASS" if p == 1 else "FAIL" for p in predictions]

            df_test["Predicted_Result"] = result_labels

            st.write("Prediction Results:")
            st.write(df_test)

    # ---------------- INDIVIDUAL ----------------

    else:

        st.subheader("Enter Student Details")

        input_data = {}

        for col in st.session_state.columns:
            input_data[col] = st.number_input(f"Enter {col}", value=0.0)

        if st.button("Predict Student"):

            input_df = pd.DataFrame([input_data])

            prediction = st.session_state.model.predict(input_df)

            if prediction[0] == 1:
                st.success("Prediction: PASS 🎉")
            else:
                st.error("Prediction: FAIL ⚠️")