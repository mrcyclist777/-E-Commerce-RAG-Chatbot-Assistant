import logging
import time
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, ConfigDict, Field

load_dotenv()

from config import (  # noqa: E402
    CHAT_MODEL,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    PERSIST_DIR,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chatbot_rag")

app = FastAPI(title="Chatbot_RAG")

embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=PERSIST_DIR,
    embedding_function=embeddings,
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 8, "fetch_k": 20},
)

llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    temperature=0.2,
    timeout=15,
    max_retries=0,
)

GREETINGS = {
    "hej",
    "hej!",
    "cześć",
    "czesc",
    "cześć!",
    "dzień dobry",
    "dzien dobry",
    "siema",
    "witaj",
}

SYSTEM_PROMPT = """Jesteś asystentem obsługi klienta sklepu internetowego.
Odpowiadaj WYŁĄCZNIE na podstawie dostarczonego KONTEKSTU z bazy wiedzy sklepu.
Jeśli w kontekście nie ma jednoznacznej odpowiedzi, powiedz wprost, że nie masz tej informacji w bazie wiedzy sklepu, i nie zgadzaj się na wymyślanie cen, stanów ani regulaminu.
Odpowiadaj zwięźle, uprzejmie i po polsku."""


class HistoryItem(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=1000)
    history: list[HistoryItem] = Field(default_factory=list, max_length=6)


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


def build_search_query(message: str, history: list[HistoryItem]) -> str:
    if len(message.split()) > 3:
        return message

    for item in reversed(history):
        if item.role == "user":
            return f"{item.content} {message}"

    return message


def build_messages(
    history: list[HistoryItem],
    context: str,
    current_message: str,
) -> list[BaseMessage]:
    messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]

    for item in history[-6:]:
        if item.role == "user":
            messages.append(HumanMessage(content=item.content))
        elif item.role == "assistant":
            messages.append(AIMessage(content=item.content))

    messages.append(
        HumanMessage(
            content=(
                f"KONTEKST Z BAZY WIEDZY:\n{context}\n\n"
                f"AKTUALNE PYTANIE KLIENTA:\n{current_message}"
            )
        )
    )
    return messages


def retrieve_documents(query: str) -> list:
    try:
        return retriever.invoke(query)
    except Exception as exc:
        logger.exception("Błąd przeszukiwania bazy wiedzy")
        raise HTTPException(
            status_code=503,
            detail="Baza wiedzy jest chwilowo niedostępna.",
        ) from exc


def generate_reply(messages: list[BaseMessage]) -> str:
    try:
        ai_msg = llm.invoke(messages)
    except Exception as exc:
        logger.exception("Błąd wywołania modelu")
        raise HTTPException(
            status_code=503,
            detail="Asystent jest chwilowo niedostępny.",
        ) from exc

    return extract_text(ai_msg.content)


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    normalized = payload.message.lower()
    if normalized in GREETINGS and not payload.history:
        return ChatResponse(
            reply="Cześć! W czym mogę pomóc? Chętnie odpowiem na pytania o produkty, wysyłkę i zwroty w naszym sklepie."
        )

    t0 = time.perf_counter()
    search_query = build_search_query(payload.message, payload.history)
    logger.info("Szukam w Chroma: %s", search_query)

    docs = retrieve_documents(search_query)
    t1 = time.perf_counter()
    logger.info("Chroma zwróciła %d dok. w %.2fs", len(docs), t1 - t0)

    if not docs:
        return ChatResponse(
            reply="Nie znalazłem odpowiednich informacji w bazie wiedzy sklepu."
        )

    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    messages = build_messages(payload.history, context, payload.message)

    reply = generate_reply(messages)
    t2 = time.perf_counter()
    logger.info("LLM odpowiedział w %.2fs", t2 - t1)

    return ChatResponse(reply=reply)


app.mount("/", StaticFiles(directory="static", html=True), name="static")
