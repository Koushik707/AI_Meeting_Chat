from langchain_community.document_loaders import TextLoader
import os
from dotenv import load_dotenv
from langchain.chat_models.base import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

def load_transcript(transcript_path: str) -> str:
    loader = TextLoader(transcript_path)
    documents = loader.load()
    print(f"Loaded transcript with {len(documents)} documents.")
    return documents[0].page_content if documents else ""

def get_llm():
    return init_chat_model(model='gpt-4o', model_provider='openai')

def get_transcript_chunks(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )
    return splitter.split_text(transcript)
    
def summarize_transcript(transcript: str) -> str:
    summarizer_llm = get_llm()
    summarizer_prompt = ChatPromptTemplate.from_messages([
        ('system', 'You are an expert summerizer, who can summerize texts from video transcripts.'),
        ('human', """Provide the summary from the given {transcript}. Only provide the summary and nothing else."""),
    ])
    
    chunks = get_transcript_chunks(transcript=transcript)
    
    summarizer_chain = summarizer_prompt | summarizer_llm | StrOutputParser()
    
    chunk_summeries = []
    if len(chunks) > 1:
        chunk_summeries = [summarizer_chain.invoke({'transcript': chunk}) for chunk in chunks]
        combined_summary ="\n\n".join(chunk_summeries)
        
        combined_summarizer_prompt = ChatPromptTemplate.from_messages([
        ('system', """You are an expert summerizer, who can summerize texts from video transcripts.
                      From these partial summaries generate a professional summary with bullet points.
         """),
        ('human', """Provide the summary from the given {transcript}. Only provide the summary and nothing else."""),
        ])
        
        combined_summarizer_chain = combined_summarizer_prompt | summarizer_llm | StrOutputParser()
        
        summary = combined_summarizer_chain.invoke({"transcript": combined_summary})

    else:
        summary = summarizer_chain.invoke({'transcript': chunks[0]})
        
    return summary


def generate_title(transcript: str) -> str:
    title_llm = get_llm()
    
    title_prompt = ChatPromptTemplate.from_messages([
        ("system", "Based on the video transcript generate a short title. Only return the title and nothing else."),
        ("human", "Transcript: {text}")
    ])
    
    title_chain = title_prompt | title_llm | StrOutputParser()
    
    return title_chain.invoke({"text": transcript[:2000]})

        

