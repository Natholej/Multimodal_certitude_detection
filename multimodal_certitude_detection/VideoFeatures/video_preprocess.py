import mediapipe as mp
import cv2
import os
import glob
import numpy as np
from tqdm import tqdm
from mediapipe.tasks.python import BaseOptions

cpu_options = BaseOptions.Delegate.CPU
base_options = mp.tasks.BaseOptions(
    model_asset_path='face_landmarker.task',
    delegate=cpu_options
)
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True
)

INPUT_VIDEO_FOLDER = "../Data/2EM_JET/Videos/segments_video/"
OUTPUT_DATA_FOLDER = "../Data/2EM_JET/Videos/reperes/"
os.makedirs(OUTPUT_DATA_FOLDER, exist_ok=True)
search_path = os.path.join(INPUT_VIDEO_FOLDER, "**", "*.mp4")
video_files = glob.glob(search_path, recursive=True)
print(f"Found {len(video_files)} video clips in subfolders.")

for video_path in tqdm(video_files, desc="Processing Videos"):
    
    with FaceLandmarker.create_from_options(options) as landmarker:
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        
        frame_counter_for_model = 0
        ms_per_frame = 1000 / fps
        current_timestamp_ms = 0.0
        
        frame_timestamps = []
        frame_landmarks_data = []
        frame_blendshapes_data = []
        frame_pose_data = []
        
        while True:
            res, frame = cap.read()
            if not res:
                break 

            if frame is None or frame.size == 0:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            try:
                result = landmarker.detect_for_video(mp_image, frame_counter_for_model)
            except Exception as e:
                print(f"\n[Error] Skipping corrupt video: {video_path}, Error: {e}")
                break 

            if result.face_landmarks:
                landmarks_list = [[lm.x, lm.y, lm.z] for lm in result.face_landmarks[0]]
                frame_landmarks_data.append(np.array(landmarks_list))
                
                blendshape_scores = [b.score for b in result.face_blendshapes[0]]
                frame_blendshapes_data.append(np.array(blendshape_scores))
                
                pose_matrix = result.facial_transformation_matrixes[0]
                frame_pose_data.append(np.array(pose_matrix))
                
            else: 
                frame_landmarks_data.append(np.full((478, 3), np.nan)) 
                frame_blendshapes_data.append(np.full((52), np.nan)) 
                frame_pose_data.append(np.full((16), np.nan))

            frame_timestamps.append(int(round(current_timestamp_ms)))
            frame_counter_for_model += 1
            current_timestamp_ms += ms_per_frame

        cap.release()

        if frame_timestamps:
            try:
                all_landmarks = np.stack(frame_landmarks_data)
                all_blendshapes = np.stack(frame_blendshapes_data)
                all_poses = np.stack(frame_pose_data)
                all_timestamps = np.array(frame_timestamps)
                
                relative_path = os.path.relpath(video_path, INPUT_VIDEO_FOLDER)
                relative_path_npz = os.path.splitext(relative_path)[0] + ".npz"
                output_path = os.path.join(OUTPUT_DATA_FOLDER, relative_path_npz)
                output_dir = os.path.dirname(output_path)
                os.makedirs(output_dir, exist_ok=True)
                
                np.savez_compressed(
                    output_path,
                    landmarks=all_landmarks,
                    blendshapes=all_blendshapes,
                    pose=all_poses,
                    timestamps=all_timestamps
                )
            except ValueError as e:
                print(f"\n[Saving Error] Could not stack arrays for {video_path}: {e}")
        
print("--- Batch Processing Complete ---")
print(f"All data saved to: {OUTPUT_DATA_FOLDER}")