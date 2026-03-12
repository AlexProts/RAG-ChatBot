# streamlit_app.py
import streamlit as st
import tempfile
import os
from openai import OpenAI

from config.config import OPENROUTER_API_KEY, JINA_API_KEY
from config.logging_config import setup_logging
from app.pipelines.indexing_pipeline import IndexingPipeline
from app.pipelines.query_pipeline import QueryPipeline
from app.processors.document_loader import DocumentLoader
from app.processors.text_splitter import TextSplitter
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore

setup_logging()

# ── Constants ──────────────────────────────────────────────
LLM_MODEL = "z-ai/glm-4.5-air:free"
LLM_BASE_URL = "https://openrouter.ai/api/v1"
CHROMA_PATH = "app/data/chroma_db"
SYSTEM_PROMPT = (
    "Ты - ассистент для работы с документами. "
    "Отвечай чётко и по делу, опираясь только на предоставленный контекст. "
    "Давай ссылку на источник (название документа и номер страницы).\n\n"
    "Контекст:\n{context}"
)

# ── Cached resources ───────────────────────────────────────

@st.cache_resource
def init_pipelines():
    embedder = EmbeddingService(api_key=JINA_API_KEY)
    db = VectorStore(persist_directory=CHROMA_PATH)
    indexing = IndexingPipeline(
        loader=DocumentLoader(),
        splitter=TextSplitter(chunk_size=1024, chunk_overlap=200),
        vectorizer=embedder,
        db=db
    )
    query = QueryPipeline(vectorizer=embedder, db=db)
    return indexing, query, db


@st.cache_resource
def init_llm():
    return OpenAI(base_url=LLM_BASE_URL, api_key=OPENROUTER_API_KEY)


# ── Page config ────────────────────────────────────────────

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide"
)

st.title("DocuMind AI")
st.caption("Задавай вопросы по загруженным документам")

# ── Init ───────────────────────────────────────────────────

indexing_pipeline, query_pipeline, vector_store = init_pipelines()
llm_client = init_llm()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ────────────────────────────────────────────────

with st.sidebar:
    st.header("Документы")

    uploaded_file = st.file_uploader(
        "Загрузить документ",
        type=["pdf", "docx"],
        help="Поддерживается PDF и DOCX"
    )

    if uploaded_file is not None:
        if st.button("Индексировать", type="primary", use_container_width=True):
            if vector_store.document_exists(uploaded_file.name):
                st.warning(f"⚠️ Документ '{uploaded_file.name}' уже индексирован.")
            else:
                with st.spinner(f"Индексирую {uploaded_file.name}..."):
                    try:
                        suffix = os.path.splitext(uploaded_file.name)[1]
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(uploaded_file.getbuffer())
                            tmp_path = tmp.name

                        indexing_pipeline.run(tmp_path, filename=uploaded_file.name)
                        os.unlink(tmp_path)

                        st.success(f"Готово: {uploaded_file.name}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Ошибка: {e}")

    st.divider()

    st.subheader("Загруженные документы")

    live_docs = vector_store.list_documents()
    if live_docs:
        for filename in live_docs:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.text(filename[:30] + "..." if len(filename) > 30 else filename)
            with col2:
                if st.button("🗑", key=f"del_{filename}", help="Удалить"):
                    try:
                        vector_store.delete_document(filename)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Ошибка: {e}")
    else:
        st.info("Документы не загружены")

    st.divider()

    if st.button("🗑 Очистить чат", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Chat ───────────────────────────────────────────────────

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Задай вопрос по документам..."):

    if not vector_store.list_documents():
        st.warning("Сначала загрузи хотя бы один документ.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Ищу релевантные фрагменты..."):
            try:
                context = query_pipeline.run(prompt)
            except Exception as e:
                st.error(f"Ошибка поиска: {e}")
                st.stop()

        try:
            response = llm_client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
                    *[{"role": m["role"], "content": m["content"]}
                      for m in st.session_state.messages[:-1]],
                    {"role": "user", "content": prompt}
                ]
            )
            answer = response.choices[0].message.content
        except Exception as e:
            st.error(f"Ошибка LLM: {e}")
            st.stop()

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})