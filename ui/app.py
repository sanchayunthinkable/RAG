"""Streamlit UI. Run the API first, then:  streamlit run ui/app.py"""
import os

import httpx
import streamlit as st
import yaml

API = os.environ.get("RAG_API_URL", "http://localhost:8000")
USERS_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "users.yaml")

st.set_page_config(page_title="Knowledge Assistant", layout="wide")
st.title("Knowledge Assistant")

with open(USERS_FILE) as f:
    users = list(yaml.safe_load(f)["users"])

with st.sidebar:
    user = st.selectbox("Signed in as (demo)", users, index=users.index("alice") if "alice" in users else 0)
    mode = st.selectbox("Retrieval mode", ["hybrid_rerank", "hybrid", "dense", "bm25"])
    rewrite = st.checkbox("Query rewrite / decomposition", value=False)
    show_debug = st.checkbox("Show retrieved passages", value=False)

question = st.text_input("Ask a question about your documents")
if st.button("Ask", type="primary") and question:
    with st.spinner("Searching and answering..."):
        r = httpx.post(f"{API}/ask", json={"question": question, "mode": mode, "rewrite": rewrite},
                       headers={"X-User": user}, timeout=180)
    if r.status_code != 200:
        st.error(f"{r.status_code}: {r.text}")
    else:
        st.session_state["last"] = {"q": question, "user": user, **r.json()}

res = st.session_state.get("last")
if res:
    if res["abstained"]:
        st.warning(res["answer"])
        st.caption(f"Abstained: {res['abstain_reason']}")
    else:
        st.markdown(res["answer"])
    if res["citations"]:
        st.subheader("Sources")
        for c in res["citations"]:
            loc = f" · page {c['page']}" if c.get("page") else ""
            with st.expander(f"[{c['id']}] {c['title']} — {c['section'] or ''}{loc}  ({c['doc_id']})"):
                st.text(c["text"])
    if len(res.get("queries", [])) > 1:
        st.caption("Search queries: " + " | ".join(res["queries"]))
    if show_debug:
        st.subheader("Retrieved passages")
        for h in res["retrieved"]:
            st.caption(f"{h['chunk_id']}  score={h['score']}  {h['debug']}")
    c1, c2, _ = st.columns([1, 1, 8])
    for col, label, rating in ((c1, "👍", 1), (c2, "👎", -1)):
        if col.button(label):
            httpx.post(f"{API}/feedback", headers={"X-User": res["user"]},
                       json={"trace_id": res["trace_id"], "question": res["q"], "rating": rating})
            st.toast("Thanks for the feedback")
    st.caption(f"trace {res['trace_id']}")
