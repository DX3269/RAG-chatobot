import streamlit as st
import requests
import os

API_UPLOAD_URL = "http://127.0.0.1:8000/upload"
API_QUERY_URL = "http://127.0.0.1:8000/query"

# Set Streamlit page config
st.set_page_config(page_title="AI-Powered PDF Assistant", page_icon="📚")

# Title
st.title("📚 AI-Powered PDF Assistant")

# Sidebar for file upload
st.sidebar.header("📂 Upload PDF Document")
uploaded_file = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])

# Upload and send PDF to backend
if uploaded_file:
    os.makedirs("temp_uploads", exist_ok=True)
    temp_file_path = os.path.join("temp_uploads", uploaded_file.name)

    # Save temporarily
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with open(temp_file_path, "rb") as f:
        files = {"file": (uploaded_file.name, f, "application/pdf")}
        response = requests.post(API_UPLOAD_URL, files=files)

    if response.status_code == 200:
        st.sidebar.success(f"✅ {uploaded_file.name} uploaded and processed!")
    else:
        st.sidebar.error("❌ Failed to process the document.")

# Query interface
st.subheader("💬 Ask a Question")
user_query = st.text_input("Type your question here:")

if st.button("Ask AI"):
    if user_query:
        response = requests.post(API_QUERY_URL, json={"query": user_query})
        if response.status_code == 200:
            answer = response.json().get("response", "No response.")
            st.markdown(f"**🤖 AI Response:** {answer}")
        else:
            st.error("❌ Error from backend.")
    else:
        st.warning("Please enter a question.")
