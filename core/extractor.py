# Extract Actionable items, Decisions and Questions
from langchain_community.document_loaders import TextLoader
import os
from dotenv import load_dotenv
from langchain.chat_models.base import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

def get_llm():
    return init_chat_model(model='gpt-4o', model_provider='openai')

def load_transcript(transcript_path: str) -> str:
    loader = TextLoader(transcript_path)
    documents = loader.load()
    return documents[0].page_content if documents else ""

def build_chain(systemPrompt: str):
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ('system', systemPrompt),
        ('human', '{text}')
    ])
    
    return (
        {'text': RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    
def extract_actionable_items(transcript: str) -> str:
    chain = build_chain(
        """
        You are an expert video analyst. From the video transcript,
        extract all action items and nothing else. For each provide
        - Task Description
        - Owener(who is responsible)
        - Deadline(if mentioned, else write "Not specified")
        Format as a numbered list. If no action items are found then say "No action items found"
        """
    )
    
    return chain.invoke(transcript)
    

def extract_key_decision(transcript: str) -> str:
    chain = build_chain(
        """
        You are expert video analyst. From the video transcript,
        extract all key decisions made and format as a numbered list and nothing else.
        If none found, say 'No key decisions found.'
        """       
    )
    
    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
    chain = build_chain(
        """
        You are an expert video analyst. From the video transcript,
        extract all unresolved questions or topics needing follow-up.
        Format as a numbered list and nothing else.
        If none found, say 'No open questio/topic found.'
        """
    )
    
    return chain.invoke(transcript)

