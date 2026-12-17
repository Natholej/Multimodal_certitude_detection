import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from tqdm import tqdm

def extract_audio_features_credible_voice_from_csv(csv_path, video_column, audio_column, sr=22050):
    df = pd.read_csv(csv_path)

    required_cols = {video_column, audio_column}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Le CSV doit contenir les colonnes {required_cols}"
        )

    rows = []

    csv_path = Path(csv_path).resolve()
    project_root = csv_path.parent.parent

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio files"):
        audio_path = row[audio_column]
        video_path = row[video_column]

        if pd.isna(audio_path) or not isinstance(audio_path, str):
            print(f"!!!Error on path : {audio_path}!!!")
            continue

        full_audio_path = (project_root / audio_path).resolve()

        if not full_audio_path.exists():
            print(f"!!!!Missing video: {full_audio_path}!!!!")
            continue

        try:
            y, sr = librosa.load(full_audio_path, sr=sr)

            # Débit de parole
            intervals = librosa.effects.split(y, top_db=30)
            total_duration = len(y) / sr
            speaking_rate = len(intervals) / total_duration if total_duration > 0 else 0

            # Centre spectral
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            spectral_centroid_mean = np.mean(spectral_centroid)

            # MFCC 1 (énergie globale)
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc1_mean = np.mean(mfccs[0])

        except Exception as e:
            print(f"Erreur de chargement pour {full_audio_path} : {e}")
            speaking_rate = 0.0
            spectral_centroid_mean = 0.0
            mfcc1_mean = 0.0

        rows.append({
            "row_index" : idx, 
            "Fichier_video": video_path,
            "Fichier_audio": audio_path,
            "speaking_rate": speaking_rate,
            "spectral_centroid_mean": spectral_centroid_mean,
            "mfcc1_mean": mfcc1_mean,
        })

    return pd.DataFrame(rows)
