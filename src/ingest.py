import re
from pathlib import Path

from langchain_community.document_loaders import WhatsAppChatLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

# --- Paths ---
# Build absolute paths so this script works from any directory
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = str(ROOT_DIR / "data")
DB_DIR = str(ROOT_DIR / "chroma_db")

EMBED_MODEL = "all-MiniLM-L6-v2"


def load_chats(data_dir: str):
    """Load all WhatsApp .txt exports from the data folder."""
    loader = DirectoryLoader(
        path=data_dir,
        glob="**/*.txt",
        loader_cls=WhatsAppChatLoader
    )
    return loader.load()


def clean_data(raw_docs):
    """
    Strip the WhatsApp timestamp/sender header from each message.
    Keeps the sender name in metadata so we can use it later.

    Example WhatsApp format:
        John Doe on 01/01/2024, 10:30 am: Hello!
    After cleaning:
        page_content = "Hello!"
        metadata["sender"] = "John Doe"
    """
    cleaned = []
    # Matches the "Name on DD/MM/YYYY, HH:MM am/pm: " prefix
    pattern = r"^(.*?) on \d{2}/\d{2}/\d{2,4}, \d{1,2}:\d{2}\u202f(?:am|pm): "

    for doc in raw_docs:
        content = doc.page_content
        match = re.search(pattern, content)

        if match:
            sender = match.group(1)
            message = re.sub(pattern, "", content).strip()

            doc.page_content = message
            doc.metadata["sender"] = sender

            # Skip empty messages (e.g. deleted messages, media omitted)
            if message:
                cleaned.append(doc)

    return cleaned


def build_vector_store(chunks, embed_model: str, db_dir: str):
    """Embed the chunks and save them to ChromaDB."""
    embeddings = HuggingFaceEmbeddings(model=embed_model)
    vec_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_dir
    )
    return vec_store


if __name__ == "__main__":
    print("Step 1/4 — Loading WhatsApp chats...")
    raw_data = load_chats(DATA_DIR)
    print(f"         Loaded {len(raw_data)} raw documents.")

    print("Step 2/4 — Cleaning messages...")
    docs = clean_data(raw_data)
    print(f"         {len(docs)} messages kept after cleaning.")

    print("Step 3/4 — Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)
    print(f"         Created {len(chunks)} chunks.")

    print("Step 4/4 — Embedding and saving to ChromaDB...")
    build_vector_store(chunks, EMBED_MODEL, DB_DIR)

    print("\nDone! Your knowledge base is ready.")
    print(f"Database saved to: {DB_DIR}")
