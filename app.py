import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Smart Expense Analyzer", layout="wide")

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Title
st.title("💰 Smart Expense Analyzer + Financial Advisor")
st.markdown("Upload your financial transactions and get AI-powered insights 📊")

# Upload CSV
uploaded_file = st.file_uploader("📂 Upload your finance dataset", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)

    # Show raw data
    st.subheader("📊 Raw Data")
    st.dataframe(data)

    # Data cleaning
    data = data.dropna()
    data = data[data["Type"] == "Expense"]

    # Predict categories
    X_vec = vectorizer.transform(data["Transaction Description"])
    data["Predicted_Category"] = model.predict(X_vec)

    # Show categorized data
    st.subheader("📌 Categorized Expenses")
    st.dataframe(data)

    # Summary
    summary = data.groupby("Predicted_Category")["Amount"].sum().sort_values(ascending=False)

    # Pie Chart
    st.subheader("📊 Expense Distribution")
    fig1, ax1 = plt.subplots()
    summary.plot(kind="pie", autopct="%1.1f%%", ax=ax1)
    ax1.set_ylabel("")
    st.pyplot(fig1)

    # Bar Chart
    st.subheader("📊 Category-wise Spending")
    st.bar_chart(summary)

    # Monthly Trend
    st.subheader("📈 Monthly Spending Trend")
    data["Date"] = pd.to_datetime(data["Date"], errors='coerce')
    monthly = data.groupby(data["Date"].dt.to_period("M"))["Amount"].sum()
    monthly.index = monthly.index.astype(str)
    st.line_chart(monthly)

    # Financial Insights
    st.subheader("💡 Smart Financial Advice")

    total_spending = summary.sum()

    for category, value in summary.items():
        percent = (value / total_spending) * 100

        if percent > 35:
            st.warning(f"⚠️ High spending on {category} ({percent:.1f}%). Consider reducing it.")
        elif percent > 20:
            st.info(f"💡 Moderate spending on {category}. Keep it balanced.")
        else:
            st.success(f"✅ Good control over {category} expenses.")

    # Top spending alert
    top_category = summary.idxmax()
    st.error(f"🚨 Highest spending category: {top_category}")

    # Download processed file
    csv = data.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Processed Data", csv, "processed_expenses.csv", "text/csv")

    st.success("✅ Analysis Completed Successfully!")