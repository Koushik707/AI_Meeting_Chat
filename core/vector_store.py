import os
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from dotenv import load_dotenv
from rich import print

load_dotenv()

def load_transcript(transcript_path: str) -> str:
    loader = TextLoader(transcript_path)
    documents = loader.load()
    return documents[0].page_content if documents else ""

def get_embedding_model() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model="text-embedding-3-small")

def build_vector_store() -> Chroma:
    transcript = load_transcript('transcript.txt')
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )
    
    chunks = splitter.create_documents([transcript])
    
    for i, chunk in enumerate(chunks):
        chunk.metadata["document_index"] = i
                
    embedding_model = get_embedding_model()
    vector_store = Chroma.from_documents(chunks, embedding_model)
    
    return vector_store

def get_retriever(vector_store: Chroma, k: int = 4):
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {'k': k}
    )

    




