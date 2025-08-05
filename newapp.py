import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Page setup
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("💳 Credit Card Fraud Detection")
st.markdown("Choose how you want to detect fraud: upload a file or manually enter transaction details.")

# Train model
@st.cache_resource
def train_model():
    df = pd.read_csv('creditcard.csv')
    X = df.drop('Class', axis=1)
    y = df['Class']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    fraud_idx = np.array(df[df['Class'] == 1].index)
    normal_idx = df[df['Class'] == 0].index
    normal_sample_idx = np.random.choice(normal_idx, len(fraud_idx), replace=False)
    under_sample_idx = np.concatenate([fraud_idx, normal_sample_idx])

    X_under = X_scaled[under_sample_idx]
    y_under = y.iloc[under_sample_idx]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_under, y_under)

    return model, scaler, X.columns

model, scaler, feature_columns = train_model()

# Mode switch
mode = st.radio("Choose Mode:", ["📁 Upload CSV File", "✏️ Manual Input"])

if mode == "📁 Upload CSV File":
    uploaded_files = st.file_uploader("Upload CSV file(s)", type="csv", accept_multiple_files=True)

    if uploaded_files:
        for uploaded_file in uploaded_files:
            st.subheader(f"📄 File: {uploaded_file.name}")
            df_uploaded = pd.read_csv(uploaded_file)

            # Check columns
            if not set(feature_columns).issubset(df_uploaded.columns):
                st.error(f"❌ Uploaded file missing required columns.")
                st.write("Expected columns:", list(feature_columns))
                continue

            scaled_data = scaler.transform(df_uploaded[feature_columns])
            predictions = model.predict(scaled_data)
            df_uploaded['Prediction'] = predictions

            fraud_df = df_uploaded[df_uploaded['Prediction'] == 1]

            # Show prediction stats
            fraud_count = len(fraud_df)
            total = len(df_uploaded)
            st.write(f"✅ Total Transactions: {total}")
            st.write(f"⚠️ Predicted Frauds: {fraud_count}")

            # 📍 Show where fraud occurred
            if fraud_count > 0:
                st.markdown("### 📌 Fraud Occurrences")
                st.dataframe(fraud_df[['Time', 'Amount']].reset_index().rename(columns={'index': 'Row Number'}))

                # Frequency of fraud amounts
                st.markdown("### 🔁 Repeated Fraud Amounts")
                repeated_frauds = fraud_df['Amount'].value_counts().reset_index()
                repeated_frauds.columns = ['Amount', 'Count']
                st.dataframe(repeated_frauds)

            # 🔍 Visuals
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Predicted Class Distribution")
                fig1, ax1 = plt.subplots()
                sns.countplot(x='Prediction', data=df_uploaded, ax=ax1)
                ax1.set_xticklabels(['Not Fraud (0)', 'Fraud (1)'])
                st.pyplot(fig1)

            with col2:
                st.markdown("### Amount Distribution by Prediction")
                fig2, ax2 = plt.subplots()
                sns.boxplot(x='Prediction', y='Amount', data=df_uploaded, ax=ax2)
                ax2.set_xticklabels(['Not Fraud', 'Fraud'])
                st.pyplot(fig2)

            # 🚨 Enhanced fraud highlight scatter plot
            st.markdown("### 🚨 Fraud Transactions Highlighted")
            fig3, ax3 = plt.subplots(figsize=(12, 6))
            ax3.scatter(df_uploaded.index, df_uploaded['Amount'],
                        c='blue', label='Normal', s=20, alpha=0.6)
            if fraud_count > 0:
                ax3.scatter(fraud_df.index, fraud_df['Amount'],
                            c='red', label='Fraud', s=60, alpha=0.8, edgecolors='black', linewidths=0.5)
            ax3.set_xlabel("Row Index", fontsize=12)
            ax3.set_ylabel("Transaction Amount", fontsize=12)
            ax3.set_title("Fraud Transactions Highlighted (Red)", fontsize=14, fontweight='bold')
            ax3.legend()
            ax3.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
            st.pyplot(fig3)

            # Download result
            st.download_button(
                label="⬇️ Download with Predictions",
                data=df_uploaded.to_csv(index=False).encode('utf-8'),
                file_name=f"{uploaded_file.name[:-4]}_predicted.csv",
                mime='text/csv'
            )

elif mode == "✏️ Manual Input":
    st.write("Enter transaction details manually below:")
    user_input = {}
    for col in feature_columns:
        user_input[col] = st.number_input(f"{col}", value=0.0)

    if st.button("Predict Fraud"):
        input_df = pd.DataFrame([user_input], columns=feature_columns)
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]

        if prediction == 1:
            st.error("⚠️ This transaction is predicted as **FRAUD**!")
        else:
            st.success("✅ This transaction is **NOT fraud**.")
