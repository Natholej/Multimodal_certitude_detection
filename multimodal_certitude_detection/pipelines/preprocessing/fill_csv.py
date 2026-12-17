import pandas as pd
import os

def fill_dataset(base_csv_path, output_csv_path, audio_dir, video_dir, transcription_dir, participant_name, start_line=2, end_line=None, file_prefix=None):
    if not os.path.exists(base_csv_path):
        return

    try:
        df = pd.read_csv(base_csv_path)
    except Exception:
        return

    if file_prefix is None:
        file_prefix = os.path.basename(os.path.normpath(audio_dir))

    cols_to_add = ['Participant', 'Réponse ', 'Fichier audio', 'Fichier_video']
    for col in cols_to_add:
        if col not in df.columns:
            df[col] = ""

    start_index = max(0, start_line - 2)
    
    if end_line is None:
        end_index = len(df)
    else:
        end_index = min(len(df), end_line - 1)

    q_num = 1

    for i in range(start_index, end_index):
        base_name = f"{file_prefix}-Q{q_num}"
        
        audio_path = os.path.join(audio_dir, f"{base_name}.mp3")
        video_path = os.path.join(video_dir, f"{base_name}.mp4")
        text_path = os.path.join(transcription_dir, f"{base_name}_whisper.txt")

        df.at[i, 'Participant'] = participant_name

        if os.path.exists(audio_path):
            df.at[i, 'Fichier audio'] = audio_path
        
        if os.path.exists(video_path):
            df.at[i, 'Fichier_video'] = video_path

        if os.path.exists(text_path):
            try:
                with open(text_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    df.at[i, 'Réponse '] = content
            except Exception:
                pass
        
        q_num += 1

    df.to_csv(output_csv_path, index=False, encoding='utf-8')
    return output_csv_path