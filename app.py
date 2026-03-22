import streamlit as st
import os
from src.rag_pipeline import RAGPipeline

st.set_page_config(
    page_title="Smart FAQ Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Smart FAQ Chatbot")
st.markdown("Powered by **Endee Vector DB** + **RAG** | Ask anything from the knowledge base!")

with st.sidebar:
    st.header("⚙️ Configuration")
    endee_url = st.text_input("Endee Server URL", value=os.getenv("ENDEE_URL", "http://localhost:8080"))
    openai_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    top_k = st.slider("Top-K results", min_value=1, max_value=10, value=3)

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base")
    uploaded_file = st.file_uploader("Upload a .txt knowledge base file", type=["txt"])

    if st.button("🔄 Ingest Knowledge Base", use_container_width=True):
        if uploaded_file and openai_key:
            with st.spinner("Ingesting documents into Endee..."):
                try:
                    pipeline = RAGPipeline(endee_url=endee_url, openai_api_key=openai_key)
                    text = uploaded_file.read().decode("utf-8")
                    count = pipeline.ingest_text(text)
                    st.success(f"Ingested {count} chunks into Endee!")
                    st.session_state["pipeline"] = pipeline
                except Exception as e:
                    st.error(f"Error: {e}")
        elif not openai_key:
            st.warning("Please enter your OpenAI API Key.")
        else:
            st.warning("Please upload a file first.")

    st.markdown("---")
    st.markdown("#### Or load sample FAQ")
    if st.button("📄 Load Sample FAQ", use_container_width=True):
        if openai_key:
            with st.spinner("Loading sample FAQ into Endee..."):
                try:
                    pipeline = RAGPipeline(endee_url=endee_url, openai_api_key=openai_key)
                    from src.sample_data import SAMPLE_FAQ
                    count = pipeline.ingest_text(SAMPLE_FAQ)
                    st.success(f"Loaded {count} FAQ chunks into Endee!")
                    st.session_state["pipeline"] = pipeline
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("Please enter your OpenAI API Key.")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📊 Stats", use_container_width=True):
            try:
                rag = st.session_state.get("pipeline") or RAGPipeline(endee_url=endee_url, openai_api_key=openai_key)
                st.json(rag.get_stats())
            except Exception as e:
                st.error(str(e))
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            try:
                rag = st.session_state.get("pipeline") or RAGPipeline(endee_url=endee_url, openai_api_key=openai_key)
                rag.clear_index()
                st.session_state.pop("pipeline", None)
                st.session_state.pop("messages", None)
                st.success("Index cleared.")
            except Exception as e:
                st.error(str(e))

tab1, tab2 = st.tabs(["💬 Chat", "🔍 Semantic Search"])

with tab1:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("📎 Sources used"):
                    for s in msg["sources"]:
                        st.markdown(f"- {s}")

    if prompt := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if "pipeline" not in st.session_state:
                if openai_key:
                    st.session_state["pipeline"] = RAGPipeline(endee_url=endee_url, openai_api_key=openai_key)
                else:
                    st.error("Please enter your OpenAI API Key in the sidebar.")
                    st.stop()

            with st.spinner("Searching Endee & generating answer..."):
                try:
                    answer, sources = st.session_state["pipeline"].query(prompt, top_k=top_k)
                    st.markdown(answer)
                    if sources:
                        with st.expander("📎 Sources used"):
                            for s in sources:
                                st.markdown(f"- {s}")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                except Exception as e:
                    err_msg = f"Error: {e}"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})

with tab2:
    st.subheader("Semantic Search")
    st.markdown("Search Endee directly without LLM answer generation — see raw retrieval results.")
    search_q = st.text_input("Enter search query")
    search_k = st.slider("Results to show", 1, 10, 5, key="search_k")

    if st.button("Search Endee"):
        if not search_q:
            st.warning("Please enter a query.")
        elif not openai_key:
            st.warning("Please enter your OpenAI API Key in the sidebar.")
        else:
            with st.spinner("Querying Endee..."):
                try:
                    rag = st.session_state.get("pipeline") or RAGPipeline(endee_url=endee_url, openai_api_key=openai_key)
                    from src.rag_pipeline import EMBEDDING_MODEL
                    q_vec = rag._embed([search_q])[0]
                    index = rag.endee_client.get_index(name="faq_knowledge_base")
                    results = index.query(vector=q_vec, top_k=search_k)

                    if not results:
                        st.info("No results found. Please ingest a knowledge base first.")
                    else:
                        for i, r in enumerate(results, 1):
                            meta = r.meta if hasattr(r, "meta") else r.get("meta", {})
                            score = r.similarity if hasattr(r, "similarity") else r.get("similarity", "N/A")
                            text = meta.get("text", "")
                            with st.expander(f"Result {i} — similarity: {score}"):
                                st.write(text)
                except Exception as e:
                    st.error(f"Error: {e}")
