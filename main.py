import os
from utils.audio_processor import process_input_file
from core.transcriber import transcribe_all_chunks
import shutil
from core.rag_builder import build_rag_chain, ask_question

def run_pipeline(source: str, language: str):
    # Example input: YouTube URL or local file path
    #english_input_source = "https://www.youtube.com/watch?v=3T3bR8sxnmo"  # Replace with your YouTube URL or local file path
    #hindi_input_source = "https://www.youtube.com/watch?v=SEWS9P4ODmc"
    
    # Process the input file (download, convert, chunk)
    chunk_paths = process_input_file(source)
    
    # Transcribe all chunks and get the full transcription
    full_transcription = transcribe_all_chunks(chunk_paths, language=language)
    
    # Write transcript to a file
    transcript_file_path = "transcript.txt"
    with open(transcript_file_path, "w", encoding="utf-8") as f:
        f.write(full_transcription) 
    
    shutil.rmtree("downloads")  # Clean up downloaded files
    
    # Chat with AI assistant about the video
    rag_chain = build_rag_chain(5)
    
    print("This is an interactive video chat assistant. Ask any questions about the video")
    while True:
        question = input('You: ').strip()
        if question.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!!!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print("AI assistant: ", answer)
    


if __name__ == "__main__":
    source_url = input("Enter the source URL:")
    language = input("Enter the language of the video:")
    audio_language = "hi" if language.strip().lower()=="hindi" else "en"
    run_pipeline(source_url, audio_language)
