import cv2
from deepface import DeepFace
from tqdm import tqdm
import os
import numpy as np
import pandas as pd
from pathlib import Path

def extract_emotion_features(
    input_csv,
    video_column="Fichier_video",
    root_dir=None,
    frame_skip=30,
    emotion_list=None,
):
    """
    input_csv: path to CSV containing video paths
    video_column: column name with video paths
    root_dir: optional base path for relative paths
    frame_skip: process one frame every N frames
    """

    if emotion_list is None:
        emotion_list = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    input_csv = Path(input_csv).resolve()
    project_root = input_csv.parent.parent

    df = pd.read_csv(input_csv, encoding="utf-8")

    nb_rows = df.shape[0]
    results = []

    idx = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing videos"):

        video_path = row[video_column]

        if pd.isna(video_path) or not isinstance(video_path, str):
            print(f"!!!Error on path : {video_path}!!!")
            continue

        video_path = video_path.strip()
        if video_path == "":
            continue

        full_video_path = (project_root / video_path).resolve()

        if not full_video_path.exists():
            print(f"Missing video: {full_video_path}")
            continue

        cap = cv2.VideoCapture(full_video_path)
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            continue

        frame_id = 0
        collected = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % frame_skip == 0:
                try:
                    analysis = DeepFace.analyze(
                        img_path=frame,
                        actions=["emotion"],
                        enforce_detection=False,
                        silent=True
                    )


                    emotion_probs = analysis[0]["emotion"]
                    collected.append([emotion_probs[e] for e in emotion_list])

                except Exception as e:
                    print(f"Error on frame {frame_id} ({video_path}): {e}")

            frame_id += 1

        cap.release()

        if len(collected) > 0:
            mean_emotions = np.mean(np.array(collected), axis=0)
        else:
            mean_emotions = np.zeros(len(emotion_list))

        feats = {emotion_list[i]: mean_emotions[i] for i in range(len(emotion_list))}
        feats["video_path"] = video_path
        feats["row_index"] = idx

        results.append(feats)

    features_df = pd.DataFrame(results)
    features_df.set_index("row_index", inplace=True)
    features_df = features_df.sort_index()

    return features_df