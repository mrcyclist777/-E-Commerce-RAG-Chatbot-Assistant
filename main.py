from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chatbot_rag")

load_dotenv()

app = FastAPI(title="Chatbot_RAG")

EMBEDDING_MODEL = "gemini-embedding-2-preview"
CHAT_MODEL = "gemini-flash-latest"  

embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
vectorstore = Chroma(
    collection_name="Chatbot_RAG",
    persist_directory="chroma_db",
    embedding_function=embeddings,
)
GREETINGS = {
    "hej", "hej!", "cześć", "czesc", "cześć!",
    "dzień dobry", "dzien dobry", "siema", "witaj",
}

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 8, "fetch_k": 12},
)
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    temperature=0.2,
    timeout=15,
    max_retries=0,
)

SYSTEM_PROMPT = """Jesteś asystentem obsługi klienta sklepu internetowego.
Odpowiadaj WYŁĄCZNIE na podstawie dostarczonego KONTEKSTU z bazy wiedzy sklepu.
Jeśli w kontekście nie ma jednoznacznej odpowiedzi, powiedz wprost, że nie masz tej informacji w bazie wiedzy sklepu, i nie zgadzaj się na wymyślanie cen, stanów ani regulaminu.
Odpowiadaj zwięźle, uprzejmie i po polsku."""

class HistoryItem(BaseModel):
    role: str  # "user" lub "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[HistoryItem] = Field(default_factory=list)

class ChatResponse(BaseModel):
    reply: str

def extract_text(content: str | list) -> str:
    if isinstance(content, str):
        return content
    parts = [
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part).strip()


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    t0 = time.perf_counter()
    normalized = payload.message.strip().lower()
    if normalized in GREETINGS and not payload.history:
        return ChatResponse(
            reply="Cześć! W czym mogę pomóc? Chętnie odpowiem na pytania o produkty, wysyłkę i zwroty w naszym sklepie."
        )

    search_query = payload.message
    if len(payload.message.split()) <= 3 and payload.history:
        last_user_msgs = [h.content for h in payload.history if h.role == "user"]
        if last_user_msgs:
            search_query = f"{last_user_msgs[-1]} {payload.message}"

    logger.info("Szukam w Chroma: %s", search_query)
    docs = retriever.invoke(search_query)
    t1 = time.perf_counter()
    logger.info("Chroma zwróciła %d dok. w %.2fs", len(docs), t1 - t0)

    if not docs:
        return ChatResponse(
            reply="Nie znalazłem odpowiednich informacji w bazie wiedzy sklepu."
        )

    context = "\n\n---\n\n".join(doc.page_content for doc in docs)

    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for item in payload.history[-6:]:
        if item.role == "user":
            messages.append(HumanMessage(content=item.content))
        else:
            messages.append(AIMessage(content=item.content))

    messages.append(
        HumanMessage(
            content=(
                f"KONTEKST Z BAZY WIEDZY:\n{context}\n\n"
                f"AKTUALNE PYTANIE KLIENTA:\n{payload.message}"
            )
        )
    )

    try:
        ai_msg = llm.invoke(messages)
    except Exception as exc:
        logger.exception("Błąd wywołania LLM")
        raise HTTPException(
            status_code=500, detail=f"Błąd LLM: {exc}"
        ) from exc

    t2 = time.perf_counter()
    logger.info("LLM odpowiedział w %.2fs", t2 - t1)

    return ChatResponse(reply=extract_text(ai_msg.content))

app.mount("/", StaticFiles(directory="static", html=True), name="static")