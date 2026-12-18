# E-Commerce RAG Chatbot Assistant

This application provides an AI customer support chatbot embedded directly on an online store page. Powered by Retrieval-Augmented Generation (RAG), it answers customer questions accurately using the store's knowledge base and product catalog.

# Project Name

- This application helps online store customers get fast, reliable answers about products, availability, shipping, and returns based on the store's text knowledge base. A vector database built with RAG reduces hallucinations and keeps responses grounded in store data. Combined with a FastAPI backend, Google Gemini models, and a floating chat widget embedded in `index.html`, it delivers a seamless storefront assistant experience.

# Installation

Backend (FastAPI & RAG Pipeline)

1. Navigate to the project directory and set up a virtual environment (or use `uv`):
   python -m venv .venv
   source .venv/Scripts/activate # or: source .venv/bin/activate on Linux/macOS

2. Create a `requirements.in` file containing the project's direct dependencies:

fastapi
uvicorn[standard]
python-dotenv
pydantic
langchain-core
langchain-chroma
langchain-google-genai
langchain-text-splitters

Then, generate a file specifying the exact versions of these libraries:

# uv pip compile requirements.in -o requirements.txt

You can then install the project on another computer using a single command:

# uv pip install -r requirements.txt

3. Create a `.env` file with your API key:
   GOOGLE_API_KEY=your_google_api_key_here

4. Build the vector database from the store knowledge base:
   uv run python ingest.py

   # or: python ingest.py

5. Run the development server:
   uv run uvicorn main:app --reload
   # or: python -m uvicorn main:app --reload

Open `http://127.0.0.1:8000/` in your browser to view the storefront and chat widget.

## Table of Contents

- [General Information](#general-information)
- [Technologies Used](#technologies-used)
- [Features](#features)
- [Screenshots](#screenshots)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

## General Information

- This project turns a plain-text store knowledge base into a persistent vector database for Retrieval-Augmented Generation (RAG). Text chunks are embedded and stored in Chroma, retrieved dynamically per customer query, and passed to a Google Gemini chat model via a FastAPI backend. The backend also serves the storefront static files (`index.html` and assets) and exposes a `POST /api/chat` endpoint consumed by a lightweight floating chat widget on the page.

## Technologies Used

- HTML5 Markup
- CSS
- JavaScript (Fetch API)
- Python
- FastAPI, Uvicorn, Pydantic
- LangChain (`langchain-chroma`, `langchain-google-genai`, `langchain-text-splitters`)
- Chroma Vector Database
- Google Gemini API (`gemini-flash-latest` & Google embeddings)
- `uv` / `python-dotenv`

## Features

- **RAG-Powered Store Support:** Retrieves relevant fragments from the store knowledge base before generating answers so responses stay grounded in shop data.
- **Vector Database Ingestion (`ingest.py`):** Splits store documentation and product descriptions into overlapping chunks and indexes embeddings into persistent storage.
- **FastAPI Backend (`main.py`):** Serves the storefront UI and exposes `POST /api/chat` with request validation and error handling.
- **Embedded Storefront Chat Widget:** Floating toggle button and chat panel integrated into `index.html` without disrupting existing store layout or graphics.
- **Conversation Context:** Passes recent chat history to provide more natural follow-up responses.

## Screenshots

![Example](./screenshots/design1.png)
![Example](./screenshots/design2.png)
![Example](./screenshots/design3.png)
![Example](./screenshots/design4.png)

## Acknowledgements

- Built as a practical RAG customer-support project combining Python, FastAPI, vector search, and Google Gemini.

## Contact

Created by [@mr_cyclist] - contact me!
