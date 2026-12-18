from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

from config import (
    DATA_PATH,
    PERSIST_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)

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

    document_ids = [
        f"{DATA_PATH.name}:{index}"
        for index in range(len(docs))
    ]

    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        ids=document_ids,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
    )
    print(f"Zapisano {len(docs)} fragmentów do '{PERSIST_DIR}' z użyciem '{EMBEDDING_MODEL}'.")


if __name__ == "__main__":
    build_vector_store()