"""Chat with your documents: Docling + Milvus Lite + a local OpenAI-compatible model.

Run with:  uv run streamlit run 6-streamlit-rag-app.py
"""

import os
from pathlib import Path
from tempfile import mkdtemp

import streamlit as st
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from langchain_openai import ChatOpenAI

load_dotenv()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EMBED_MODEL_ID = os.getenv("EMBED_MODEL_ID", "ibm-granite/granite-embedding-small-english-r2")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "granite")
LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_TOKENS = 512
SAMPLE = Path("data/AR_2020_WEB2.pdf")
UPLOAD_TYPES = ["pdf", "docx", "pptx", "xlsx", "html", "md", "png", "jpg"]

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only the context below. "
            "If the context doesn't contain the answer, say you don't know.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL_ID)


@st.cache_resource
def get_answer_chain():
    llm = ChatOpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, model=LLM_MODEL, temperature=0)
    return PROMPT | llm | StrOutputParser()


@st.cache_resource(show_spinner="Converting and indexing with Docling...")
def build_retriever(files: tuple[tuple[str, bytes], ...]):
    """Convert, chunk, embed, and index the given files. Cached per set of files."""
    workdir = Path(mkdtemp())
    paths = []
    for name, data in files:
        path = workdir / Path(name).name
        path.write_bytes(data)
        paths.append(str(path))

    tokenizer = HuggingFaceTokenizer.from_pretrained(EMBED_MODEL_ID, max_tokens=MAX_TOKENS)
    chunks = DoclingLoader(
        file_path=paths,
        export_type=ExportType.DOC_CHUNKS,
        chunker=HybridChunker(tokenizer=tokenizer),
    ).load()

    vectorstore = Milvus.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name="docling_streamlit",
        connection_args={"uri": str(workdir / "milvus.db")},
        index_params={"index_type": "FLAT", "metric_type": "COSINE"},
        drop_old=True,
    )
    return vectorstore.as_retriever(search_kwargs={"k": TOP_K}), len(chunks)


def pages(doc) -> list[int]:
    items = doc.metadata["dl_meta"]["doc_items"]
    return sorted({p["page_no"] for item in items for p in item.get("prov", [])})


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            where = ", ".join(map(str, s["pages"]))
            label = "page" if len(s["pages"]) == 1 else "pages"
            st.markdown(f"**[{i}] {s['file']}**, {label} {where}  \n_{s['headings']}_")
            st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


def main():
    st.set_page_config(page_title="Docling RAG", page_icon="📚")
    st.title("📚 Chat with your documents")

    with st.sidebar:
        st.header("Documents")
        uploads = st.file_uploader(
            "Upload files, or leave empty to use the sample annual report",
            type=UPLOAD_TYPES,
            accept_multiple_files=True,
        )
        st.caption(f"Model: `{LLM_MODEL}` at `{LLM_BASE_URL}`  \nEmbeddings: `{EMBED_MODEL_ID}`")

    if uploads:
        files = tuple((f.name, f.getvalue()) for f in uploads)
    else:
        files = ((SAMPLE.name, SAMPLE.read_bytes()),)

    retriever, n_chunks = build_retriever(files)
    st.sidebar.success(f"Indexed {len(files)} file(s) into {n_chunks} chunks")

    if st.session_state.get("files") != [name for name, _ in files]:
        st.session_state.files = [name for name, _ in files]
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                show_sources(msg["sources"])

    if question := st.chat_input("Ask anything about your documents..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            hits = retriever.invoke(question)
            context = "\n\n---\n\n".join(h.page_content for h in hits)
            try:
                answer = st.write_stream(
                    get_answer_chain().stream({"context": context, "question": question})
                )
            except Exception as e:  # most often: the model server isn't running
                st.error(f"Couldn't reach the model at {LLM_BASE_URL}: {e}")
                return
            sources = [
                {
                    "file": Path(h.metadata.get("source", "")).name,
                    "pages": pages(h),
                    "headings": " > ".join(h.metadata["dl_meta"].get("headings") or []),
                    "text": h.page_content,
                }
                for h in hits
            ]
            show_sources(sources)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


if __name__ == "__main__":
    main()
