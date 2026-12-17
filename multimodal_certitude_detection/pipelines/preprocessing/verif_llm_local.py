import os
import time
import csv
import pandas as pd
from tqdm import tqdm
import ollama

####### ollama pull mistral-nemo ########

MODEL_NAME = "mistral-nemo" 

# New paths based on auto_tr.py output
INPUT_CSV = "../../Documents/bdd_premver_incomplete.csv"
BASE_PATH = "../../"

TRANSCRIPTION_DIRS = {
    "1er_jet": "Documents/videos_certitude/1er_jet/transcriptions/raw",
    "2em_jet": "Documents/videos_certitude/2em_jet/transcriptions/raw"
}

OUTPUT_DIRS = {
    "1er_jet": "Documents/videos_certitude/1er_jet/transcriptions/llm",
    "2em_jet": "Documents/videos_certitude/2em_jet/transcriptions/llm"
}


def correct_text_local(text, question_text=None, retry_count=3):

    context_str = ""
    if question_text:
        context_str = f"CONTEXTE (Question posée) : {question_text}"

    system_instruction = f"""
Tu es un expert en correction de transcription (Whisper) en français.
Ton rôle est de corriger l'orthographe, la grammaire et les mots mal entendus en t'aidant du contexte.

RÈGLES ABSOLUES :
1. Ne change pas le sens, le ton, ni la structure des phrases.
2. Ne bavarde pas. Renvoie uniquement le texte corrigé.
3. Si le texte est vide, renvoie-le tel quel.
"""

    user_prompt = f"""
{context_str}

Voici le texte brut à corriger :
---
{text}
---

Renvoie uniquement la version corrigée :
"""

    current_retry = 0
    while current_retry < retry_count:
        try:
            response = ollama.chat(model=MODEL_NAME, messages=[
                {'role': 'system', 'content': system_instruction},
                {'role': 'user', 'content': user_prompt},
            ], options={
                'temperature': 0.1, 
                'num_ctx': 8192,
            })
            
            result = response['message']['content']
            if result:
                return result.strip()
            raise ValueError("Empty response")

        except Exception as e:
            current_retry += 1
            if "Connection refused" in str(e):
                print("\nCRITICAL: Ollama is not running. Run 'ollama serve' or open the app.")
                exit(1)
            time.sleep(1)

    return text


if __name__ == "__main__":
    print(f"Starting correction using GPU (Model: {MODEL_NAME})...")
    
    df = pd.read_csv(os.path.join(BASE_PATH, "Documents/bdd_premver_incomplete.csv"))
    
    questions_map = {}
    for _, row in df.iterrows():
        if pd.notna(row.get('Fichier audio')) and pd.notna(row.get('Question')):
            audio_basename = os.path.basename(row['Fichier audio'])

            transcription_filename = os.path.splitext(audio_basename)[0] + "_whisper.txt"
            questions_map[transcription_filename] = row['Question']
    
    for jet_name, input_rel_path in TRANSCRIPTION_DIRS.items():
        input_dir = os.path.join(BASE_PATH, input_rel_path)
        output_dir = os.path.join(BASE_PATH, OUTPUT_DIRS[jet_name])
        
        if not os.path.exists(input_dir):
            print(f"Skipping {jet_name}: folder not found at {input_dir}")
            continue
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nProcessing: {jet_name.upper()}")
        
        files = [f for f in os.listdir(input_dir) if f.endswith(".txt")]
        
        if not files:
            print(f"  No files found in {input_dir}")
            continue

        for fname in tqdm(files, desc=f"  Files"):
            raw_file_path = os.path.join(input_dir, fname)
            final_file_path = os.path.join(output_dir, fname.replace("_whisper.txt", "_final.txt"))

            if os.path.exists(final_file_path):
                continue

            try:
                with open(raw_file_path, 'r', encoding="utf-8") as f:
                    raw_text = f.read()

                if not raw_text.strip():
                    continue

                current_question = questions_map.get(fname)
                
                corrected_text = correct_text_local(raw_text, question_text=current_question)

                with open(final_file_path, "w", encoding="utf-8") as f:
                    f.write(corrected_text)

            except Exception as e:
                print(f"  Error processing {fname}: {e}")

    print("\nAll processing completed.")