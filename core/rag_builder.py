import os
from dotenv import load_dotenv
from langchain.chat_models.base import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document
from core.vector_store import build_vector_store, get_retriever

load_dotenv()

def get_llm():
    return init_chat_model(model='gpt-4o', model_provider='openai')

def format_docs(docs: list[Document]):
    return "\n\n".join([doc.page_content for doc in docs])

def build_rag_chain(top_k: int = 4):
    vector_store = build_vector_store()
    retriever = get_retriever(vector_store, top_k)
    
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """
         You are an expert assistant. Answer the user's question based ONLY on the video transcript context provided below.
         
         If the answer is not found in the context, say:
         "I couldn't find this information in the video transcript."
         
         Always be concise and precise. If quoting someone, mention it clearly.
         
         Context from video transcript:
         {context}
         """),
        ("human", "Question: {question}")
    ])
    
    chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain


def ask_question(rag_chain, question: str) -> str:
    print(f"Question: {question}")
    
    return rag_chain.invoke(question)
    
  

