import os
from pydoc import doc
import warnings 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

warnings.filterwarnings("ignore")

pdf_path = "D:/week1/transformer_attention_reference.pdf"

print(f"Loading PDF: {pdf_path}")
loader = PyPDFLoader(pdf_path)
pages = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

chunks = text_splitter.split_documents(pages)
print(f"Created {len(chunks)} chunks from {len(pages)}")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("Embeddings loaded successfully!\n")

sample_embedding = embeddings.embed_query("Hello World")
# print(f"embedding dimensions: {len(sample_embedding)}")
# print(f"first 5 values: {sample_embedding[:5]}\n")

persist_directory = "./chroma_db"

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_name="pdf_collection"

)

print(f"Stored {len(chunks)} chunks in ChromaDB!")
print(f"Data Saved to: {os.path.abspath(persist_directory)}")

query = "why attention exists?"

results = vector_store.similarity_search(query, k=3)

for doc in results:
    print(f'{doc.page_content[:200]}...\n')
    print()