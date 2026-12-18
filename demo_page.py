"""Minimal Streamlit UI for the Week 1 v2 `/ask` demo.

Run:
  streamlit run demo_page.py
"""

import json
import os

import httpx
import streamlit as st

WORKDIR_CMD = "/"
DEFAULT_API_BASE_URL = os.environ.get("API_BASE_URL", "https://aie-xiu3.onrender.com")
MODELS = ["gpt-4o-mini", "gpt-4o", "o3-mini"]


def build_payload(question: str, model: str, use_documents: bool) -> dict:
    return {
        "question": question,
        "model": model,
        "use_documents": use_documents,
    }


def render_curl(base_url: str, payload: dict) -> str:
    body = json.dumps(payload)
    return (
        f'curl -s -X POST {base_url.rstrip("/")}/ask '
        f'-H "Content-Type: application/json" '
        f"-d '{body}'"
    )


def call_json(method: str, url: str, payload: dict | None = None) -> tuple[int, dict | str]:
    try:
        if method == "POST":
            response = httpx.post(url, json=payload, timeout=120.0)
        else:
            response = httpx.get(url, timeout=5.0)

        try:
            return response.status_code, response.json()
        except json.JSONDecodeError:
            return response.status_code, response.text
    except httpx.ConnectError:
        return 0, {"error": f"Cannot reach {url}. Start the API server first."}
    except httpx.HTTPError as exc:
        return 0, {"error": str(exc)}


def render_attempts(data: dict | str) -> None:
    if not isinstance(data, dict):
        return

    attempts = data.get("attempts", [])
    if not attempts:
        return

    st.markdown("### Attempts")
    for attempt in attempts:
        status = "passed" if attempt.get("ok") else "failed"
        title = f"Attempt {attempt.get('attempt')}: {attempt.get('step')} ({status})"
        with st.expander(title, expanded=True):
            st.write(attempt.get("message"))
            if attempt.get("raw_output"):
                st.markdown("**Raw model output**")
                st.code(attempt["raw_output"], language="json")
            if attempt.get("validation_error"):
                st.markdown("**Validation error**")
                st.code(attempt["validation_error"], language="text")


def render_response_summary(data: dict | str) -> None:
    if not isinstance(data, dict) or "error" in data:
        return

    answer = data.get("answer")
    if isinstance(answer, dict):
        st.markdown("### Answer")
        st.write(answer.get("answer", ""))
        st.caption(
            f"confidence: {answer.get('confidence')} | "
            f"sources_needed: {answer.get('sources_needed')}"
        )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Model", str(data.get("model", "-")))
    metric_cols[1].metric("Tokens", str(data.get("tokens_used", "-")))
    metric_cols[2].metric("Latency", f"{data.get('latency_ms', '-')} ms")
    metric_cols[3].metric("Cost", f"${data.get('cost_usd', '-')}")


def render_sources(data: dict | str) -> None:
    if not isinstance(data, dict) or not data.get("used_documents"):
        return

    st.markdown("### Sources")
    sources = data.get("sources", [])
    if not sources:
        st.info("No documents in the database yet. Upload some at /ingest-ui first.")
        return

    for source in sources:
        title = (
            f"[{source['n']}] {source['file_name']} · "
            f"chunk {source['chunk_index']} · score {source['score']:.2f}"
        )
        with st.expander(title):
            st.write(source["text"])


st.set_page_config(page_title="Week 1 v2 /ask Demo", layout="centered")
st.title("RAG and Internal Knownlege")


with st.form("ask_form"):
    question = st.text_area(
        "Question",
        "Ask about Project Mangement from PMP Book with the internal source turned on",
        height=100,
    )
    model = st.selectbox("Model", MODELS, index=0)
    use_documents = st.checkbox(
        "Respond from internal knowledge",
        value=True,
        help="On: answer only from your uploaded documents. Off: answer from the model's general knowledge.",
    )
    submitted = st.form_submit_button("Ask", type="primary")

payload = build_payload(question, model, use_documents)
base_url = st.sidebar.text_input("API base URL", DEFAULT_API_BASE_URL)

# Quick links built from the API address above, so they follow it (local or Render).
api_root = base_url.rstrip("/")
st.sidebar.markdown("### Links")
st.sidebar.link_button("📄 Upload documents", f"{api_root}/ingest-ui", width="stretch")
st.sidebar.link_button("🔧 API docs", f"{api_root}/docs", width="stretch")
#st.markdown("### Request")
#st.code(render_curl( base_url , payload), language="bash")

 
if submitted:
    with st.spinner("Calling /ask..."):
        status, data = call_json("POST", f"{base_url.rstrip('/')}/ask", payload)
    st.markdown("### Response")
    st.markdown(f"**HTTP {status}**" if status else "**Request failed**")
    render_response_summary(data)
    render_sources(data)
    render_attempts(data)
    st.markdown("### Raw JSON")
    st.json(data)


col1, col2 = st.columns(2)
with col1:
    if st.button("Check API health"):
        status, data = call_json("GET", f"{base_url.rstrip('/')}/health")
        st.markdown(f"**HTTP {status}**" if status else "**Not connected**")
        st.json(data)

