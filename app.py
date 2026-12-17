import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv(override=True)

def _get_secret(key: str, default: str = "") -> str:
    value = os.getenv(key)
    if value:
        return value
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default

# Load Groq & LangSmith settings from .env (local) or Streamlit Secrets (cloud)
groq_key = _get_secret("GROQ_API_KEY")
if groq_key:
    os.environ["GROQ_API_KEY"] = groq_key

langsmith_key = _get_secret("LANGSMITH_API_KEY")
if langsmith_key:
    endpoint = _get_secret("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    project = _get_secret("LANGSMITH_PROJECT", "zyro-hr-rag")

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = langsmith_key
    os.environ["LANGCHAIN_API_KEY"] = langsmith_key
    os.environ["LANGSMITH_ENDPOINT"] = endpoint
    os.environ["LANGCHAIN_ENDPOINT"] = endpoint
    os.environ["LANGSMITH_PROJECT"] = project
    os.environ["LANGCHAIN_PROJECT"] = project

from langsmith import traceable
import pdfplumber

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Distance
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser




# ============================================================
# 1. CONFIGURATION
# ============================================================
load_dotenv()
CORPUS_PATH = "./zyro-dynamics-hr-corpus"
DEFAULT_MODEL = "openai/gpt-oss-120b"


st.set_page_config(page_title="Zyro Dynamics HR Assistant", page_icon="🏢", layout="wide")

# ============================================================
# 2. PROMPTS
# ============================================================
RAG_PROMPT = ChatPromptTemplate.from_template("""\nYou are an HR assistant for Zyro Dynamics.\nAnswer using ONLY the provided context.
If the answer is not available in the context, clearly say that you don't have that information.
Keep your answer professional and clear.

Context:
{context}

Question:
{question}
""")

GUARDRAIL_PROMPT = ChatPromptTemplate.from_template("""
You are an HR scope classifier.
Determine whether the question is related to company HR topics, including leave, salary,
reimbursement, benefits, compensation and company policies.
Respond with exactly one word: IN_SCOPE or OUT_OF_SCOPE.
Question: {question}
""")

REFUSAL_MESSAGE = (
    "I'm an HR assistant and can only help with company HR policies such as leave, "
    "salary, reimbursement and benefits."
)


# ============================================================
# 3. PDF EXTRACTION + CHUNKING + EMBEDDINGS + QDRANT RETRIEVER
# ============================================================
@st.cache_resource(show_spinner="Building HR knowledge base (first run can take a while)...")
def build_retriever(corpus_path):
    if not os.path.isdir(corpus_path):
        raise FileNotFoundError(f"Corpus directory not found: {corpus_path}")

    documents = []
    pdf_files = [f for f in os.listdir(corpus_path) if f.lower().endswith(".pdf")]
    if not pdf_files:
        raise ValueError("No PDF files found in the corpus directory.")

    # PDFPlumber: extract tables and regular text separately
    for filename in pdf_files:
        pdf_path = os.path.join(corpus_path, filename)
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                tables = page.find_tables()
                table_boxes = [table.bbox for table in tables]

                # Table extraction: each table row becomes a Document
                for table_id, table in enumerate(tables, start=1):
                    rows = table.extract()
                    if not rows or len(rows) < 2:
                        continue

                    headers = [str(cell or "").strip() for cell in rows[0]]
                    for row_id, row in enumerate(rows[1:], start=1):
                        content = " | ".join(
                            f"{header}: {str(value).strip()}"
                            for header, value in zip(headers, row)
                            if header and value is not None and str(value).strip()
                        )
                        if content:
                            documents.append(Document(
                                page_content=content,
                                metadata={
                                    "source": filename,
                                    "page": page_num,
                                    "type": "table",
                                    "table_id": table_id,
                                    "row_id": row_id,
                                },
                            ))

                # Normal text, excluding text located inside table bounding boxes
                def outside_tables(obj):
                    if obj.get("object_type") != "char":
                        return True
                    x = (obj["x0"] + obj["x1"]) / 2
                    y = (obj["top"] + obj["bottom"]) / 2
                    return not any(
                        x0 <= x <= x1 and y0 <= y <= y1
                        for x0, y0, x1, y1 in table_boxes
                    )

                text = page.filter(outside_tables).extract_text()
                if text and text.strip():
                    documents.append(Document(
                        page_content=text,
                        metadata={"source": filename, "page": page_num, "type": "text"},
                    ))

    # Chunking (same notebook configuration)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No content extracted/chunked from the PDFs.")

    # Embeddings (same model/configuration)
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )

    # Qdrant in-memory vector store (same settings)
    vectorstore = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embedding_model,
        location=":memory:",
        collection_name="hr_policies",
        distance=Distance.COSINE,
    )
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 15, "fetch_k": 20, "lambda_mult": 0.5},
    )
    return retriever, len(pdf_files), len(documents), len(chunks)


# ============================================================
# 4. RAG CHAIN
# ============================================================
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)



def rag_chain(question, retriever, llm_model):
    docs = retriever.invoke(question)
    context = format_docs(docs)
    chain = RAG_PROMPT | llm_model | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    sources = [
        {
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "?"),
            "type": doc.metadata.get("type", "text"),
            "content": doc.page_content,
        }
        for doc in docs
    ]
    return {"answer": answer, "sources": sources}



# ============================================================
# 5. GUARDRAIL + ASK BOT
# ============================================================
@traceable(name="ask_bot")
def ask_bot(question, retriever, llm_model, use_guardrail=True):
    if use_guardrail:
        guardrail_chain = GUARDRAIL_PROMPT | llm_model | StrOutputParser()
        verdict = guardrail_chain.invoke({"question": question})
        if "OUT_OF_SCOPE" in verdict.upper():
            return {
                "answer": REFUSAL_MESSAGE,
                "sources": [],
                "guardrail": "OUT_OF_SCOPE",
            }

    result = rag_chain(question, retriever, llm_model)
    result["guardrail"] = "IN_SCOPE"
    return result


# ============================================================
# 6. SIDEBAR SETTINGS + SAMPLE QUESTIONS
# ============================================================
with st.sidebar:
    st.title("🏢 Zyro Dynamics")
    st.subheader("Settings")

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        api_key = st.text_input("Groq API Key", type="password")

    st.divider()
    selected_model = st.selectbox(
        "LLM Model",
        [
            "openai/gpt-oss-120b"
        ],
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    enable_guardrail = st.toggle("Enable HR Guardrail", value=True)

    st.divider()
    st.subheader("Sample Questions")
    sample_questions = [
        "How many casual leaves do I get per year?",
        "How does my Earned Leave accrue every month?",
        "How much Earned Leave can I carry forward?",
        "What is the salary range for an L4 employee?",
        "When does my salary get credited?",
        "Who is the Prime Minister of India?",
    ]
    for question in sample_questions:
        if st.button(question, use_container_width=True):
            st.session_state.pending_question = question

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ============================================================
# 7. MAIN UI
# ============================================================
st.title("🏢 Zyro Dynamics HR Policy Assistant")
st.caption("AI-powered HR Policy Question Answering System")
st.divider()


# ============================================================
# 8. INITIALIZE MODEL + KNOWLEDGE BASE
# ============================================================
if not api_key:
    st.info("Please enter your Groq API key in the sidebar or set GROQ_API_KEY in your .env file.")
    st.stop()

try:
    llm_model = ChatGroq(
        groq_api_key=api_key,
        model=selected_model,
        temperature=temperature,
        max_tokens=500,
    )
    retriever, num_pdfs, num_docs, num_chunks = build_retriever(CORPUS_PATH)
except Exception as exc:
    st.error(f"Initialization Error: {exc}")
    st.stop()


# ============================================================
# 9. KNOWLEDGE BASE METRICS
# ============================================================
metric1, metric2, metric3 = st.columns(3)
metric1.metric("PDF Documents", num_pdfs)
metric2.metric("Extracted Sections", num_docs)
metric3.metric("Total Chunks", num_chunks)
st.divider()


# ============================================================
# 10. CHAT HISTORY + SOURCE DISPLAY
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 Welcome to Zyro Dynamics HR Assistant. Ask me anything about company HR policies.",
            "sources": [],
            "guardrail": "IN_SCOPE",
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("guardrail") == "OUT_OF_SCOPE":
            st.warning("🛡️ Out-of-scope question blocked.")
        if message.get("sources"):
            with st.expander(f"📚 View Sources ({len(message['sources'])})"):
                for index, source in enumerate(message["sources"], start=1):
                    st.markdown(f"**Source {index}**")
                    st.write(f"Document: {source['source']}")
                    st.write(f"Page: {source['page']}")
                    st.write(f"Type: {source['type']}")
                    st.code(source["content"])
                    st.divider()


# ============================================================
# 11. USER INPUT (sample button or chat)
# ============================================================
if "pending_question" in st.session_state:
    user_query = st.session_state.pop("pending_question")
else:
    user_query = st.chat_input("Ask an HR policy question...")


# ============================================================
# 12. RESPONSE GENERATION
# ============================================================
if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Checking scope and searching HR policies..."):
            try:
                response = ask_bot(
                    question=user_query,
                    retriever=retriever,
                    llm_model=llm_model,
                    use_guardrail=enable_guardrail,
                )
                st.markdown(response["answer"])
                if response["guardrail"] == "OUT_OF_SCOPE":
                    st.warning("🛡️ Your question is outside HR scope.")
                if response["sources"]:
                    with st.expander("📚 View Sources"):
                        for index, source in enumerate(response["sources"], start=1):
                            st.markdown(f"**Source {index}**")
                            st.write(f"Document: {source['source']}")
                            st.write(f"Page: {source['page']}")
                            st.write(f"Type: {source['type']}")
                            st.code(source["content"])
                            st.divider()
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response["answer"],
                    "sources": response["sources"],
                    "guardrail": response["guardrail"],
                })
            except Exception as exc:
                error_message = f"Error: {exc}"
                st.error(error_message)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                    "guardrail": "ERROR",
                })
