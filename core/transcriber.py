from urllib import response

import whisper
import os
from openai import OpenAI
from dotenv import load_dotenv
from whisper import model

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY") or ""

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL_NAME", "small") # tiny, base, small, medium, large

_openai_transcribe_model = None

def load_openai_model():
    global _openai_transcribe_model
    print(f"Loading OpenAI transcribe model:")
    if _openai_transcribe_model is None:
        _openai_transcribe_model = OpenAI()
    return _openai_transcribe_model     


def transcribe_chunk(chunk_path: str, language: str = "en") -> str:
    #model = load_whisper_model(WHISPER_MODEL_NAME)
    model = load_openai_model()
    
    if language != "en":
        with open(chunk_path, "rb") as audio_file:
            transcript = model.audio.transcriptions.create(
                    model="gpt-4o-transcribe",
                    file=audio_file,
                    language=language
                    ).text
        
        response = model.responses.create(
            model="gpt-4o",
            input=f"""Translate this {language} text to English: {transcript}.
            Only return the translated text without any additional commentary or formatting."""
            )
        
        return response.output_text
    
    else:
        with open(chunk_path, "rb") as audio_file:
            response = model.audio.transcriptions.create(
                    model="gpt-4o-transcribe",
                    file=audio_file,
                    ).text
        
        return response


def transcribe_all_chunks(chunk_paths: list[str], language: str = "en") -> str:
    full_transcription = ""
    for chunk_path in chunk_paths:
        print(f"Transcribing chunk: {chunk_path}")
        transcription = transcribe_chunk(chunk_path, language=language)
        full_transcription += transcription + " "
    return full_transcription