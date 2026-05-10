from datetime import date
from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- Paths ---
ROOT_DIR = Path(__file__).parent.parent
DB_DIR = str(ROOT_DIR / "chroma_db")

# --- Models (local Ollama — no API key needed) ---
OLLAMA_MODEL = "qwen2.5:7b"
EMBED_MODEL = "all-MiniLM-L6-v2"


def build_chain():
    """Build the full RAG chain: retriever → prompt → LLM → answer."""
    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)

    embeddings = HuggingFaceEmbeddings(model=EMBED_MODEL)
    vec_db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    retriever = vec_db.as_retriever(search_kwargs={"k": 3})

    # Bake today's date into the prompt string directly — not as a {template}
    # variable — because create_stuff_documents_chain only forwards {input}
    # and {context}, so any extra template variable causes a formatting error.
    today = date.today().strftime("%B %d, %Y")
    system_prompt = (
        f"Today is {today}. "
        "You are a helpful assistant that answers questions about WhatsApp conversations. "
        "Use the chat messages below to answer the question. "
        "If you don't find the answer in the messages, say you're not sure.\n\n"
        "Chat messages:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])

    doc_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, doc_chain)


# Build the chain once when this module is first imported.
# This avoids rebuilding Chroma + embeddings + LLM on every question.
rag_chain = build_chain()


def get_answer(query: str) -> dict:
    """
    Ask a question about the WhatsApp chats.
    Returns a dict with 'answer' and 'context' (source documents).
    """
    return rag_chain.invoke({"input": query})

response = get_answer("When did i first text sharma?")
print(response["answer"])