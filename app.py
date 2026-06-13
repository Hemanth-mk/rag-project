# frontend/app.py
import streamlit as st
import requests

st.set_page_config(page_title="Advanced AI Document Analytics", layout="wide")

st.markdown("""
<style>
.main { background-color: #0E1117; }
h1 { color: #00BFFF; text-align: center; }
.stButton>button { background-color: #00BFFF; color: white; border-radius: 10px; width: 100%; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("📚 AI Conversational Document Intelligence")
st.markdown("<center>Stateful Multi-Turn Chat Engine Optimized for low RAM footprint</center>", unsafe_allow_html=True)
st.divider()

BACKEND_URL = "http://localhost:8000"

# Initialize persistence memory array inside streamlit context container
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_references" not in st.session_state:
    st.session_state.last_references = []

# Sidebar for heavy infrastructure operations (Document Ingestion Upload Layout)
with st.sidebar:
    st.header("📂 Document Control Center")
    uploaded_files = st.file_uploader("Upload reference logs(PDF, Word, Text, Images)", type=["pdf", "txt", "docx", "png", "jpg", "jpeg"], accept_multiple_files=True)
    if uploaded_files:
        if st.button("🏗️ Process & Build Database Index"):
            with st.spinner("Parsing documents into disk storage..."):
                files_payload = [("files", (f.name, f.getvalue(), f.type)) for f in uploaded_files]
                try:
                    response = requests.post(f"{BACKEND_URL}/upload", files=files_payload)
                    if response.status_code == 200:
                        st.success(response.json()["message"])
                except Exception as e:
                    st.sidebar.error(f"Backend offline: {e}")
    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.session_state.last_references = []
        st.rerun()

# 1. FIXED DISPLAY: Beautifully loop and display historical chat timeline interface FIRST
st.subheader("💬 Conversation Logs")
if not st.session_state.chat_history:
    st.caption("No logs recorded yet. Ask your first document question below!")
else:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

st.divider()

# 2. FIXED INPUT CONTEXT: Use a clean Submit Form to prevent Infinite Rerun loops
with st.form(key="chat_input_form", clear_on_submit=True):
    query = st.text_input("🔍 Ask a question about your files:", placeholder="Type your detailed analytical question here...")
    submit_button = st.form_submit_button(label="🚀 Execute Search")

# 3. INTERACTION LOOP: Run ONLY when the button is explicitly pressed
if submit_button and query:
    # Render user prompt instantly
    with st.chat_message("user"):
        st.markdown(query)
        
    # Format current historical tracking state to pass to API
    payload_history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat_history]
    
    # Dispatch network invocation to backend
    with st.chat_message("assistant"):
        with st.spinner("Stitching context shards..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/query", 
                    json={"question": query, "history": payload_history, "top_k": 15}
                )
                if response.status_code == 200:
                    data = response.json()
                    ai_answer = data.get("answer")
                    st.markdown(ai_answer)
                    
                    # Store variables inside session memory strings safely
                    st.session_state.chat_history.append({"role": "user", "content": query})
                    st.session_state.chat_history.append({"role": "assistant", "content": ai_answer})
                    st.session_state.last_references = data.get("results", [])
                    
                    # Force a clean single refresh now that data state is locked
                    st.rerun()
                else:
                    st.error("API Error processing retrieval loops.")
            except Exception as e:
                st.error(f"Connection timed out: {e}")

# 4. DISPLAY SOURCE CITATIONS FOR THE LAST ACTIVE TURN
if st.session_state.last_references:
    st.divider()
    st.markdown("<h3 style='color:#00FFAA;'>📚 Verification Citations Used in Last Response:</h3>", unsafe_allow_html=True)
    cols = st.columns(2)
    for idx, item in enumerate(st.session_state.last_references):
        with cols[idx % 2].expander(f"📄 [{idx+1}] Source: {item['file']} (Page {item['page']})"):
            st.write(f"*{item['text']}*")