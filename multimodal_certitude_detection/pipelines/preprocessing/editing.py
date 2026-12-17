import os
import csv
from pydub import AudioSegment, silence
import pandas as pd
import re
from pathlib import Path

def auto_split_segment(file_path, csv_path, min_silence_len=400, silence_thresh=-40):
    if not os.path.exists(file_path):
        return

    audio = AudioSegment.from_file(file_path)
    silences = silence.detect_silence(
        audio, 
        min_silence_len=min_silence_len, 
        silence_thresh=silence_thresh
    )

    best_split_point = None
    max_silence_duration = 0

    for start, end in silences:
        if start < 100 or end > len(audio) - 100:
            continue     
        duration = end - start
        if duration > max_silence_duration:
            max_silence_duration = duration
            best_split_point = start + (duration / 2)

    if best_split_point is None:
        return

    base, ext = os.path.splitext(file_path)
    new_file_part_2 = f"{base}b{ext}"
    export_fmt = ext.replace('.', '')
    
    part1 = audio[:best_split_point]
    part2 = audio[best_split_point:]
    
    part1.export(file_path, format=export_fmt)
    part2.export(new_file_part_2, format=export_fmt)

    if os.path.exists(csv_path):
        _update_csv_split(csv_path, file_path, new_file_part_2, int(best_split_point))

def merge_segments(file_path_1, file_path_2, output_path, csv_path, silence_between=50):
    if not (os.path.exists(file_path_1) and os.path.exists(file_path_2)):
        return

    audio1 = AudioSegment.from_file(file_path_1)
    audio2 = AudioSegment.from_file(file_path_2)
    silence_gap = AudioSegment.silent(duration=silence_between)
    merged = audio1 + silence_gap + audio2
    
    ext = os.path.splitext(output_path)[1].replace('.', '')
    merged.export(output_path, format=ext)

    if os.path.abspath(file_path_1) != os.path.abspath(output_path):
        if os.path.exists(file_path_1):
            os.remove(file_path_1)

    if os.path.abspath(file_path_2) != os.path.abspath(output_path):
        if os.path.exists(file_path_2):
            os.remove(file_path_2)

    if os.path.exists(csv_path):
        _update_csv_merge(csv_path, file_path_1, file_path_2, output_path)

def _update_csv_split(csv_path, file_path, new_file_part_2, split_point):
    rows = []
    header = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        try: header = next(reader)
        except StopIteration: pass
        rows = list(reader)

    target_filename = os.path.basename(file_path)
    new_filename_base = os.path.basename(new_file_part_2)
    new_rows = []

    for row in rows:
        if row[0] == target_filename:
            try:
                start, end = int(row[1]), int(row[2])
                global_split = start + split_point
                new_rows.append([target_filename, start, global_split])
                new_rows.append([new_filename_base, global_split, end])
            except ValueError:
                new_rows.append(row)
        else:
            new_rows.append(row)

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if header: writer.writerow(header)
        writer.writerows(new_rows)

def _update_csv_merge(csv_path, file_path_1, file_path_2, output_path):
    rows = []
    header = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        try: header = next(reader)
        except StopIteration: pass
        rows = list(reader)

    name1 = os.path.basename(file_path_1)
    name2 = os.path.basename(file_path_2)
    out_name = os.path.basename(output_path)
    
    start_global = None
    end_global = None

    for row in rows:
        if row[0] == name1: start_global = row[1]
        if row[0] == name2: end_global = row[2]

    new_rows = []
    merged_added = False

    for row in rows:
        if row[0] == name1 or row[0] == name2:
            if not merged_added and start_global and end_global:
                new_rows.append([out_name, start_global, end_global])
                merged_added = True
        else:
            new_rows.append(row)

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if header: writer.writerow(header)
        writer.writerows(new_rows)

def rename_segments_and_csv(dir_audio, csv_path, prefix):
    audio_files = [f for f in os.listdir(dir_audio) if f.endswith('.mp3')]
    audio_files.sort(key=lambda x: int(re.findall(r'\d+', x)[-1]) if re.findall(r'\d+', x) else 0)

    name_mapping = {}
    temp_renames = []

    for i, old_name in enumerate(audio_files, 1):
        temp_name = f"TEMP_{i}_{old_name}"
        os.rename(os.path.join(dir_audio, old_name), os.path.join(dir_audio, temp_name))
        final_name = f"{prefix}-Q{i}.mp3"
        temp_renames.append((temp_name, final_name))
        name_mapping[old_name] = final_name

    for temp_name, final_name in temp_renames:
        os.rename(os.path.join(dir_audio, temp_name), os.path.join(dir_audio, final_name))

    df_ts = pd.read_csv(csv_path)
    df_ts["nom_segment"] = df_ts["nom_segment"].map(name_mapping)
    df_ts.to_csv(csv_path, index=False)