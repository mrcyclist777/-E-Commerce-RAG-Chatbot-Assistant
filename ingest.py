from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DATA_PATH = Path("data/knowledge_base_for_RAG.txt")
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "Chatbot_RAG"
EMBEDDING_MODEL = "gemini-embedding-2-preview"  


def build_vector_store() -> None:
    raw_text = DATA_PATH.read_text(encoding="utf-8")

    splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs = splitter.create_documents(
        texts=[raw_text],
        metadatas=[{"source": DATA_PATH.name}],
    )

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
    )
    print(f"Zapisano {len(docs)} fragmentów do '{PERSIST_DIR}' z użyciem '{EMBEDDING_MODEL}'.")


if __name__ == "__main__":
    build_vector_store()