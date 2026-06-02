import yt_dlp
import os
from typing import Any
import subprocess
from pydub import AudioSegment

DOWNLOAD_DIR = r"C:\Users\v-komishra\OneDrive - Microsoft\Documents\AI_Meeting_Chat\downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_ops: dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "192",
        }],
        "quiet": True,
    }

    with yt_dlp.YoutubeDL(ydl_ops) as ydl: #type: ignore
        info = ydl.extract_info(url, download=True)
        filename =  ydl.prepare_filename(info).replace(".webm", ".wav").replace(".m4a", ".wav")
        
    return filename


# def convert_to_wav(input_file: str) -> str:
    """Converts an audio file to WAV format using pydub."""
    output_file = os.path.splitext(input_file)[0] + "_Converted.wav"
    audio = AudioSegment.from_file(input_file).set_channels(1).set_frame_rate(16000) # mono-audio 16KHz 
    audio.export(output_file, format="wav")
    return output_file

def convert_to_wav_ffmpeg(input_file: str) -> str:
    """Converts an audio file to WAV format using ffmpeg."""
    output_file = os.path.splitext(input_file)[0] + "_Converted.wav"
    command = [
        "ffmpeg",
        "-i", input_file,
        "-ac", "1",  # mono
        "-ar", "16000",  # 16 KHz
        output_file
    ]
    subprocess.run(command, check=True)
    return output_file


def chunk_audio_file(wav_path: str, chunk_minutes: int = 10) -> list[str]:
    audio = AudioSegment.from_wav(wav_path)
    chunk_length_ms = chunk_minutes * 60 * 1000 #convert to milliseconds
    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_length_ms)):
        chunk = audio[start: start + chunk_length_ms]
        chunk_file_path = f"{os.path.splitext(wav_path)[0]}_chunk_{i}.wav"
        chunk.export(chunk_file_path, format="wav")
        chunks.append(chunk_file_path)
    return chunks


def process_input_file(source: str) -> list[str]:
    wav_path: str = ""
    if source.startswith("https://www.youtube.com") or source.startswith("http://www.youtube.com"):
        print(f"Downloading audio from YouTube URL: {source}")
        wav_path = download_youtube_audio(source)
    else:
        print(f"Processing local audio file: {source}")
        wav_path = source
    converted_wav_path = convert_to_wav_ffmpeg(wav_path)
    
    print(f"Chunking audio file: {converted_wav_path}")
    chunk_paths = chunk_audio_file(converted_wav_path, chunk_minutes=10)
    
    print(f"Generated {len(chunk_paths)} audio chunks.")
    
    return chunk_paths