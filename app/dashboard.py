import streamlit as st
import requests
import pandas as pd

API_BASE = "http://127.0.0.1:8000"

st.title("LLM Observability Dashboard")

# -------------------------
# Prompt Input Section
# -------------------------
st.subheader("🔍 Generate Response")

with st.form("prompt_form"):
    prompt = st.text_area("Enter your prompt:", height=100)
    submitted = st.form_submit_button("Generate Response")

    if submitted and prompt:
        with st.spinner("Generating response..."):
            try:
                response = requests.post(f"{API_BASE}/", params={"prompt": prompt}).json()
                
                st.success("Response Generated!")
                st.write(f"**Response:**\n{response['response']}")
                st.write(f"**Tokens** - Input: {response['input_tokens']}, Output: {response['output_tokens']}")
                st.write(f"**Latency:** {response['latency']:.2f}s")
                st.write(f"**Similarity Score:** {response['similarity']:.3f}")
                st.write(f"**Hallucination Detected:** {'Yes' if response['hallucination'] else 'No'}")
                
            except Exception as e:
                st.error(f"Error: {str(e)}")

st.divider()

# -------------------------
# Fetch Summary Stats
# -------------------------
st.subheader("📊 Summary Statistics")

try:
    summary = requests.get(f"{API_BASE}/evaluation/summary").json()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Evaluations", summary["total_evaluations"])
    with col2:
        st.metric("Average Similarity Score", round(summary["average_similarity_score"], 3))
    with col3:
        st.metric("Hallucinations Detected", summary["hallucination_count"])
except Exception as e:
    st.error(f"Error fetching summary stats: {str(e)}")

st.divider()

# -------------------------
# Model Performance Stats
# -------------------------
st.subheader("🚀 Model Performance")

try:
    model_stats = requests.get(f"{API_BASE}/stats/model").json()
    
    if model_stats:
        model_df = pd.DataFrame(model_stats)
        st.dataframe(model_df, use_container_width=True)
    else:
        st.write("No model statistics available")
except Exception as e:
    st.error(f"Error fetching model stats: {str(e)}")

st.divider()

# -------------------------
# Hallucination Table
# -------------------------
st.subheader("⚠️ Hallucinated Responses")

try:
    hallucinations = requests.get(f"{API_BASE}/evaluation/hallucination").json()

    if hallucinations:
        df = pd.DataFrame(hallucinations)
        st.dataframe(df, use_container_width=True)
        st.info(f"Total hallucinations detected: {len(df)}")
    else:
        st.success("✅ No hallucinations detected")
except Exception as e:
    st.error(f"Error fetching hallucinations: {str(e)}")

st.divider()

# -------------------------
# Failed Responses
# -------------------------
st.subheader("❌ Low Quality Responses")

try:
    failures = requests.get(f"{API_BASE}/evaluation/failures").json()

    if failures:
        df = pd.DataFrame(failures)
        st.dataframe(df, use_container_width=True)
        st.warning(f"Total low quality responses: {len(df)}")
    else:
        st.success("✅ No low quality responses detected")
except Exception as e:
    st.error(f"Error fetching failures: {str(e)}")

st.divider()

# -------------------------
# All Logs / History
# -------------------------
st.subheader("📝 Request Logs")

try:
    logs = requests.get(f"{API_BASE}/logs").json()
    
    if logs:
        logs_df = pd.DataFrame(logs)
        st.dataframe(logs_df, use_container_width=True)
    else:
        st.write("No logs available")
except Exception as e:
    st.error(f"Error fetching logs: {str(e)}")