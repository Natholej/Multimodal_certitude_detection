import glob
import os
import numpy as np
import cv2  
from tqdm import tqdm

OUTPUT_DATA_FOLDER = "../Data/2EM_JET/Videos/reperes/"
INPUT_VIDEO_FOLDER = "../Data/2EM_JET/Videos/segments_video/"

FRAME_TOLERANCE = 20

search_path = os.path.join(OUTPUT_DATA_FOLDER, "**", "*.npz")
npz_files = glob.glob(search_path, recursive=True)

print(f"Auditing frame counts for {len(npz_files)} files...")
print(f"Allowing a tolerance of +/- {FRAME_TOLERANCE} frames.")

mismatch_files = []
good_files = 0

for npz_path in tqdm(npz_files, desc="Validating frame counts"):
    
    try:
        data = np.load(npz_path)
        npz_frames = data['timestamps'].shape[0]
    except Exception as e:
        mismatch_files.append((npz_path, f"CRITICAL: Failed to load .npz file: {e}"))
        continue

    rel_path_npz = os.path.relpath(npz_path, OUTPUT_DATA_FOLDER)
    rel_path_mp4 = os.path.splitext(rel_path_npz)[0] + ".mp4"
    mp4_path = os.path.join(INPUT_VIDEO_FOLDER, rel_path_mp4)

    if not os.path.exists(mp4_path):
        mismatch_files.append((npz_path, f"WARNING: Source .mp4 file not found at {mp4_path}"))
        continue

    cap = cv2.VideoCapture(mp4_path)
    mp4_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    difference = abs(npz_frames - mp4_frames)
    
    if difference > FRAME_TOLERANCE:
        mismatch_files.append((npz_path, f"Mismatch: NPZ has {npz_frames} frames, but MP4 has {mp4_frames} (Diff: {difference})"))
    else:
        good_files += 1

print("\n--- FRAME COUNT AUDIT COMPLETE ---")
print(f"Total Files Checked: {len(npz_files)}")
print(f"Files within tolerance ({good_files} / {len(npz_files)})")
print(f"Files with Mismatch: {len(mismatch_files)} / {len(npz_files)}")

if mismatch_files:
    print("\nList of Mismatched Files:")
    for f, reason in mismatch_files:
        print(f"  - {f}\n    Reason: {reason}")