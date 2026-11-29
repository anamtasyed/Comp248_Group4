import streamlit as st
from graph_app import run_inquiry

st.set_page_config(page_title="BeautySphere AI Prototype", page_icon="✨")
st.title("BeautySphere AI — Research Prototype")
st.caption("Ask beauty and skincare ingredient/product questions (not medical advice).")

if "messages" not in st.session_state:
    st.session_state.messages = []

show_debug = st.sidebar.checkbox("Show reflection & source debug info", value=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg.get("warning"):
            st.warning(msg["warning"])

        if show_debug and msg.get("meta"):
            with st.expander("Reflection & Sources"):
                st.json(msg["meta"])

prompt = st.chat_input("Ask about skincare ingredients, barrier care, or sensitive skin...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving sources, summarizing, and reflecting..."):
            result = run_inquiry(prompt)

        answer = result.get("final_answer") or result.get("draft_answer", "")
        warning = result.get("warning", "")
        meta = {
            "source_ids": result.get("source_ids", []),
            "faithfulness": result.get("faithfulness"),
            "relevance": result.get("relevance"),
            "safety_passed": result.get("safety_passed"),
            "revision_count": result.get("revision_count"),
            "approved": result.get("approved"),
            "feedback": result.get("feedback"),
        }

        st.markdown(answer)
        if warning:
            st.warning(warning)
            
        if show_debug:
            with st.expander("Reflection & Sources"):
                st.json(meta)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "warning": warning,
            "meta": meta,
        }
    )