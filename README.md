# Agentic AI RAG Chatbot

## Overview

This project implements a Retrieval-Augmented Generation (RAG) chatbot
over the **"Agentic AI for Executives"** ebook. The chatbot ingests the
PDF, splits it into semantic chunks, generates embeddings using Google's
Gemini Embedding model, stores them in Pinecone, and uses a LangGraph
workflow to retrieve relevant context before generating grounded answers
with Gemini 3.5 Flash.

The application exposes a simple **Flask-based chat interface** that
returns: - Final answer - Retrieved context chunks - Confidence score

------------------------------------------------------------------------

## Architecture

``` text
                   PDF
                    │
                    ▼
            PyPDFLoader
                    │
                    ▼
      RecursiveCharacterTextSplitter
                    │
                    ▼
       Gemini Embedding Model
                    │
                    ▼
         Pinecone Vector Database
                    │
────────────────────────────────────────────
                User Question
                    │
                    ▼
               Flask UI/API
                    │
                    ▼
                 LangGraph
          ┌─────────┴─────────┐
          │                   │
          ▼                   ▼
Retrieve Relevant Chunks   Gemini 3.5 Flash
          │                   │
          └─────────┬─────────┘
                    ▼
 Grounded Answer + Context + Confidence
```

------------------------------------------------------------------------

## Project Structure

``` text
agentic-ai-rag/
│── app.py
│── ingest.py
│── rag_graph.py
│── llm.py
│── vector_store.py
│── requirements.txt
│── .env
│── README.md
├── templates/
│   └── index.html
└── data/
    └── Ebook-Agentic-AI.pdf
```

------------------------------------------------------------------------

## Features

-   PDF ingestion using PyPDFLoader
-   Intelligent text chunking
-   Gemini embedding generation
-   Pinecone vector database
-   LangGraph-based RAG pipeline
-   Grounded answer generation
-   Flask chat interface
-   Retrieved context display
-   Confidence score for retrieval

------------------------------------------------------------------------

## Prerequisites

-   Python 3.10+
-   Pinecone account and index
-   Google AI Studio API key

------------------------------------------------------------------------

## Installation

### 1. Clone the repository

``` bash
git clone <your-repository-url>
cd agentic-ai-rag
```

### 2. Create a virtual environment

macOS/Linux

``` bash
python3 -m venv venv
source venv/bin/activate
```

Windows

``` bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## Environment Variables

Create a `.env` file in the project root.

``` env
GOOGLE_API_KEY=your_google_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_index_name
```

------------------------------------------------------------------------

## Create the Pinecone Index

Create a **Dense** index with: - Metric: Cosine - Dimension: 3072

------------------------------------------------------------------------

## Ingest the PDF

Place the ebook inside:

``` text
data/Ebook-Agentic-AI.pdf
```

Run:

``` bash
python ingest.py
```

This will: 1. Load the PDF. 2. Split it into chunks. 3. Generate
embeddings. 4. Store the vectors in Pinecone.

------------------------------------------------------------------------

## Run the Chatbot

``` bash
python app.py
```

Open:

``` text
http://127.0.0.1:5000
```

Ask questions through the web interface.

------------------------------------------------------------------------

## RAG Workflow

1.  User submits a question.
2.  LangGraph starts the workflow.
3.  Pinecone retrieves the top matching chunks.
4.  The retrieved context is added to the prompt.
5.  Gemini generates an answer **only from the retrieved context**.
6.  Flask returns:
    -   Final answer
    -   Retrieved context
    -   Confidence score

------------------------------------------------------------------------

## Sample Queries

1.  Why is orchestration important in Agentic AI systems?
2.  How does Agentic AI differ from traditional AI?
3.  What is the difference between Agentic AI and Robotic Process Automation (RPA)?
4.  Explain the role of multi-agent systems.
5.  What are some practical applications of Agentic AI?
6.  What are the key takeaways from the book?

------------------------------------------------------------------------

## Technologies Used

-   Python
-   Flask
-   LangChain
-   LangGraph
-   Google Gemini 3.5 Flash
-   Google Gemini Embeddings
-   Pinecone
-   PyPDFLoader
