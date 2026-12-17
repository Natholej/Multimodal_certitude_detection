import cv2
from deepface import DeepFace
import os
import numpy as np
import pandas as pd
from datetime import datetime

def extract_emotions_from_videos(folder_path, name, n_files=80,frame_skip=30):
    
    emotion_list = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    results = []

    for i in range(1, n_files + 1):
        video_name = f"{name}-Q{i}.mp4"
        video_path = os.path.join(folder_path, video_name)
        if not os.path.isfile(video_path):
            print(f"File not found: {video_path}")
            continue

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"Cannot open video: {video_name}")
            continue
        
        frame_id = 0
        collected = []

        print(f"Processing {video_name} ...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % frame_skip == 0:
                try:
                    analysis = DeepFace.analyze(
                        frame,
                        actions=["emotion"],
                        enforce_detection=False,
                        silent=True
                    )
                    emotion_probs = analysis[0]["emotion"]
                    collected.append([emotion_probs[e] for e in emotion_list])
                except Exception as e:
                    print(f"Error on frame {frame_id}: {e}")

            frame_id += 1

        cap.release()

        if len(collected) > 0:
            mean_emotions = np.mean(np.array(collected), axis=0)
        else:
            mean_emotions = np.zeros(len(emotion_list))

        results.append(
            {"video": video_name, **{emotion_list[i]: mean_emotions[i] for i in range(len(emotion_list))}}
        )

    df = pd.DataFrame(results)
    return df

def launch_emotion_extraction():
    path = "../Documents/videos_certitude/segments_video/"
    folders = ["nathan2", "ali2", "thomas2", "thibault2"]

    all_results = []
    total_time = 0

    for folder in folders:
        start_time = datetime.now()
        folder_path = os.path.join(path, folder)
        df = extract_emotions_from_videos(folder_path, folder[:-1])
        df["participant"] = folder
        all_results.append(df)

        datetime_diff = datetime.now() - start_time
        print(f"Processed folder {folder} in {datetime_diff}")
        total_time += datetime_diff.total_seconds()

    print(f"Total processing time: {total_time} seconds")

    final_df = pd.concat(all_results, ignore_index=True)

    final_df.to_csv("emotion_features.csv", index=False)
    print(final_df.head())


def test_video():
    video_path = "../Documents/videos_certitude/segments_video/nathan2/nathan-Q1.mp4"
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    try:
        analysis = DeepFace.analyze(
            frame,
            actions=["emotion"],
            enforce_detection=False,
            silent=True
        )
        print(analysis)
    except Exception as e:
        print(f"Error on frame 1: {e}")

launch_emotion_extraction()