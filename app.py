"""Basic Streamlit UI for the Tower Site Assistant. Run: streamlit run app.py"""
import streamlit as st
from agent import build_agent, ask

st.set_page_config(page_title="Tower Site Assistant", page_icon="📡")
st.title("📡 Tower Site Assistant")
st.caption("Read-only advisory tool · all data is fictional · no live telemetry · no actions are taken")

@st.cache_resource
def get_agent():
    return build_agent()

def show_trace(trace):
    with st.expander(f"Tool trace ({len(trace)} calls)"):
        for i, t in enumerate(trace, 1):
            st.markdown(f"**{i}. `{t['tool']}`**")
            st.json(t["args"])
            st.code(t.get("result", "")[:4000])

st.session_state.setdefault("history", [])
for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("trace") is not None:
            show_trace(m["trace"])

q = st.chat_input("Ask a field question, e.g. include the site ID and panel image path if relevant…")
if q:
    st.session_state.history.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Consulting tools…"):
            answer, trace = ask(get_agent(), q)
        st.markdown(answer)
        show_trace(trace)
    st.session_state.history.append({"role": "assistant", "content": answer, "trace": trace})
