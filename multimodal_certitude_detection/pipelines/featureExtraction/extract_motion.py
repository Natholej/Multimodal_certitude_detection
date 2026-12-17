import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from pathlib import Path
from mediapipe.tasks.python.vision import face_landmarker
from mediapipe.tasks.python.vision import FaceLandmarkerOptions


def create_face_landmarker(model_path="face_landmarker.task"):
    cpu_options = BaseOptions.Delegate.CPU
    base_options = mp.tasks.BaseOptions(
        model_asset_path=model_path,
        delegate=cpu_options
    )

    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False
    )

    return FaceLandmarker, options


def get_indices_from_connections(connections):
    res = set()
    for conn in connections:
        res.add(conn[0])
    return sorted(res)

LEFT_EYE = get_indices_from_connections(mp.solutions.face_mesh.FACEMESH_LEFT_EYE)
RIGHT_EYE = get_indices_from_connections(mp.solutions.face_mesh.FACEMESH_RIGHT_EYE)
LEFT_BROW = get_indices_from_connections(mp.solutions.face_mesh.FACEMESH_LEFT_EYEBROW)
RIGHT_BROW = get_indices_from_connections(mp.solutions.face_mesh.FACEMESH_RIGHT_EYEBROW)
MOUTH = get_indices_from_connections(mp.solutions.face_mesh.FACEMESH_LIPS)
LEFT_IRIS = get_indices_from_connections(mp.solutions.face_mesh.FACEMESH_LEFT_IRIS)
RIGHT_IRIS = get_indices_from_connections(mp.solutions.face_mesh.FACEMESH_RIGHT_IRIS)


def compute_motion_features(landmarks_array):
    """
    landmarks_array: (frames, 478, 3)
    """

    def region_motion(indices):
        pts = landmarks_array[:, indices, :2]
        diffs = np.diff(pts, axis=0)
        motion = np.linalg.norm(diffs, axis=2)
        return np.nanmean(motion), np.nanstd(motion)

    regions = {
        "left_eye": LEFT_EYE + LEFT_IRIS,
        "right_eye": RIGHT_EYE + RIGHT_IRIS,
        "left_brow": LEFT_BROW,
        "right_brow": RIGHT_BROW,
        "mouth": MOUTH,
    }

    features = {}
    for name, idx in regions.items():
        mean_m, std_m = region_motion(idx)
        features[f"{name}_motion_mean"] = mean_m
        features[f"{name}_motion_std"] = std_m

    return features


def extract_landmarks_from_video(video_path, FaceLandmarker, options):
    """
    Returns (frames, 478, 3) landmark array
    """

    if not os.path.exists(video_path):
        print(f"Erreur path : {video_path}")
        return None

    with FaceLandmarker.create_from_options(options) as landmarker:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        ms_per_frame = 1000 / fps

        frame_idx = 0
        timestamp_ms = 0.0
        landmarks_all = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            try:
                result = landmarker.detect_for_video(mp_image, int(timestamp_ms))
            except Exception as e:
                print(f"Exception : {e}")
                break

            if result.face_landmarks:
                lm = [[p.x, p.y, p.z] for p in result.face_landmarks[0]]
                landmarks_all.append(np.array(lm))
            else:
                landmarks_all.append(np.full((478, 3), np.nan))

            frame_idx += 1
            timestamp_ms += ms_per_frame

        cap.release()

    if len(landmarks_all) == 0:
        print("!!!len(landmarks_wall) = 0!!!")
        return None

    return np.stack(landmarks_all)



def extract_motion_features(
    input_csv,
    video_column="Fichier_video",
    model_path="face_landmarker.task"
    ):
    """
    input_csv: path to the csv that contains the paths
    video_column: column name with video paths
    """

    input_csv = Path(input_csv).resolve()
    project_root = input_csv.parent.parent

    df = pd.read_csv(input_csv, encoding="utf-8")

    FaceLandmarker, options = create_face_landmarker(model_path)

    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing videos"):
        video_path = row[video_column]
        if pd.isna(video_path):
            continue

        if not isinstance(video_path, str):
             continue

        video_path = video_path.strip()
        if video_path == "":
          continue


        full_video_path = (project_root / video_path).resolve()

        if not full_video_path.exists():
            print(f"Missing video: {full_video_path}")
            continue


        landmarks = extract_landmarks_from_video(
            str(full_video_path), FaceLandmarker, options
        )

        if landmarks is None or landmarks.ndim != 3:
            print(f"{full_video_path} ---------------ERROR NO LANDMARKS---------------")
            continue

        feats = compute_motion_features(landmarks)
        feats["video_path"] = video_path
        feats["row_index"] = idx

        results.append(feats)

    features_df = pd.DataFrame(results)

    return features_df
