import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Title
st.title("Telecom Customer Churn Prediction Dashboard")

# Loading results
cross_accuracy = pd.read_csv("Telecom_churn_Pred.csv")  
cross_accuracy = cross_accuracy.sort_values(by="Accuracy", ascending=False)
# Showing raw data
st.subheader("Model Performance Accuracy")
st.dataframe(cross_accuracy)

# Barplot of Accuracy Scores
st.subheader("Accuracy Score Comparison")
fig, ax = plt.subplots(figsize=(10, 5))
colors = sns.color_palette("husl", len(cross_accuracy))
sns.barplot(x="Method used", y="Accuracy", data=cross_accuracy, palette=colors, ax=ax)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
st.pyplot(fig)


# dropdown to select model and show details
selected_model = st.selectbox("Select a model to view details", cross_accuracy["Method used"])
model_details = cross_accuracy[cross_accuracy["Method used"] == selected_model]
st.markdown(f"### Details for: `{selected_model}`")
st.dataframe(model_details)
