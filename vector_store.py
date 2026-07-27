import os

from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

from llm import embedding_model

load_dotenv()

pinecone_client = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

pinecone_index = pinecone_client.Index(
    os.getenv("PINECONE_INDEX_NAME")
)

vector_store = PineconeVectorStore(
    index=pinecone_index,
    embedding=embedding_model,
)