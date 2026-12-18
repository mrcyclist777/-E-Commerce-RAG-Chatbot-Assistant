import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "knowledge_base_for_RAG.txt"
PERSIST_DIR = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "Chatbot_RAG"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-2"
)

CHAT_MODEL = os.getenv(
    "CHAT_MODEL",
    "gemini-flash-latest"
)
