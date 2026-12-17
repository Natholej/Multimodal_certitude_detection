import os
import torch
import pandas as pd
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from tqdm import tqdm
import re

def load_whisper_model(model_id="openai/whisper-large-v3"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        use_safetensors=True
    ).to(device)

    processor = AutoProcessor.from_pretrained(model_id)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=0 if device == "cuda" else -1,
        chunk_length_s=30,
        return_timestamps=True,
    )
    return pipe

def transcribe_from_csv(input_csv, asr_pipeline, base_path=""):
    """
    Reads audio file paths from a CSV and transcribes them.
    Output goes to ../videos_certitude/{1er_jet or 2em_jet}/transcriptions/raw/
    """
    
    if not os.path.exists(input_csv):
        print(f"Error: CSV file not found: {input_csv}")
        return
    
    df = pd.read_csv(input_csv)
    
    if 'Fichier audio' not in df.columns:
        print("Error: 'Fichier audio' column not found in CSV")
        return
    
    audio_files = df['Fichier audio'].dropna().unique().tolist()
    
    print(f"Found {len(audio_files)} audio files to transcribe")
    
    for audio_path in tqdm(audio_files, desc="Transcribing"):
        full_audio_path = os.path.join(base_path, audio_path) if base_path else audio_path
        
        if not os.path.exists(full_audio_path):
            print(f"\nWarning: Audio file not found: {full_audio_path}")
            continue
        
        if "1er_jet" in audio_path:
            output_dir = os.path.join(base_path, "Documents/videos_certitude/1er_jet/transcriptions/raw")
        elif "2em_jet" in audio_path:
            output_dir = os.path.join(base_path, "Documents/videos_certitude/2em_jet/transcriptions/raw")
        else:
            output_dir = os.path.join(base_path, "Documents/videos_certitude/transcriptions/raw")
        
        os.makedirs(output_dir, exist_ok=True)
        
        audio_basename = os.path.basename(audio_path)
        output_filename = os.path.splitext(audio_basename)[0] + "_whisper.txt"
        output_path = os.path.join(output_dir, output_filename)
        if os.path.exists(output_path):
            continue
        try:
            result = asr_pipeline(full_audio_path, generate_kwargs={"language": "fr"})
            
            segments = result.get("chunks", [])
            lines = []
            for seg in segments:
                start, end = seg["timestamp"]
                text = seg["text"].strip()
                lines.append(f"[{start:.2f} --> {end:.2f}] {text}")
            
            full_text = "\n".join(lines)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(full_text)
                
        except Exception as e:
            print(f"\nError processing {audio_basename}: {e}")
            continue

def clean_timestamps_recursive(root_folder):
  
    pattern = r"\[\d+\.\d+\s-->\s\d+\.\d+\]\s*"
    
    print("\nStarting cleanup of timestamps...")
    for current_root, dirs, files in os.walk(root_folder):
        txt_files = [f for f in files if f.endswith(".txt")]
        
        for filename in txt_files:
            file_path = os.path.join(current_root, filename)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                clean_content = re.sub(pattern, "", content)
                
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(clean_content.strip())
            except Exception as e:
                print(f"Error cleaning {filename}: {e}")

if __name__ == "__main__":
    
    INPUT_CSV = "../../Documents/bdd_premver_incomplete.csv"
    BASE_PATH = "../../"

    pipeline_obj = load_whisper_model()
    transcribe_from_csv(INPUT_CSV, pipeline_obj, BASE_PATH)
    
    print("Transcriptions saved.")

    clean_timestamps_recursive(os.path.join(BASE_PATH, "Documents/videos_certitude/1er_jet/transcriptions/raw"))
    clean_timestamps_recursive(os.path.join(BASE_PATH, "Documents/videos_certitude/2em_jet/transcriptions/raw"))