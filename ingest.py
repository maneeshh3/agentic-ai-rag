from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vector_store import vector_store, pinecone_index

print("Deleting existing vectors from Pinecone")
pinecone_index.delete(delete_all=True)

print("Loading PDF")
pdf_loader = PyPDFLoader("data/Ebook-Agentic-AI.pdf")
documents = pdf_loader.load()

print(f"Loaded {len(documents)} pages.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=100,
)

document_chunks = text_splitter.split_documents(documents)

print(f"Created {len(document_chunks)} chunks.")

print("\nSample Chunks:\n")

for i, chunk in enumerate(document_chunks[:3]):
    print("=" * 80)
    print(f"Chunk {i + 1}")
    print(f"Page: {chunk.metadata.get('page', 'Unknown')}")
    print(chunk.page_content[:500])
    print()

print("Uploading chunks to Pinecone")
vector_store.add_documents(document_chunks)

print(f"\nSuccessfully stored {len(document_chunks)} chunks in Pinecone.")