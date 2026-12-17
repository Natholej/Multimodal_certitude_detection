from pydub import AudioSegment, silence
import os
import statistics
import csv

def segment_audio(input_audio_path, output_dir, prefix, format="mp3"):
    BASE_MIN_SILENCE_LEN = 4200
    BASE_MERGE_TOLERANCE = 5200
    BASE_KEEP_SILENCE = 1200
    BASE_END_PADDING = 2200
    MIN_SEGMENT_DURATION = 2600
    INTELLIGENT_MERGE = True

    os.makedirs(output_dir, exist_ok=True)
    print(f"Chargement de l’audio {input_audio_path}...")
    audio = AudioSegment.from_file(input_audio_path).set_frame_rate(48000).set_channels(1)

    print("Analyse automatique du signal...")

    chunks = [
        audio[i:i + 1000].dBFS
        for i in range(0, len(audio), 1000)
        if audio[i:i + 1000].dBFS != float("-inf")
    ]

    sample_dBFS = audio.dBFS
    median_dBFS = statistics.median(chunks) if chunks else sample_dBFS
    dynamic_range = max(chunks) - min(chunks) if chunks else 0

    print(f"Volume moyen : {sample_dBFS:.1f} dBFS")
    print(f"Médiane : {median_dBFS:.1f} dBFS | Dynamique : {dynamic_range:.1f} dB")

    SILENCE_THRESH = median_dBFS + 10

    SILENCE_THRESH = max(SILENCE_THRESH, -60)
    SILENCE_THRESH = min(SILENCE_THRESH, -42)

    if dynamic_range > 40:
        SILENCE_THRESH -= 3

    if sample_dBFS < -42:
        SILENCE_THRESH = min(SILENCE_THRESH, sample_dBFS + 8)

    if dynamic_range < 15:
        MIN_SILENCE_LEN = int(BASE_MIN_SILENCE_LEN * 1.2)
        MERGE_TOLERANCE = int(BASE_MERGE_TOLERANCE * 1.3)
        END_PADDING = BASE_END_PADDING + 200
    else:
        MIN_SILENCE_LEN = BASE_MIN_SILENCE_LEN
        MERGE_TOLERANCE = BASE_MERGE_TOLERANCE
        END_PADDING = BASE_END_PADDING

    KEEP_SILENCE = BASE_KEEP_SILENCE

    print(f"Paramètres ajustés :")
    print(f"   • SILENCE_THRESH   = {SILENCE_THRESH:.1f} dBFS")
    print(f"   • MIN_SILENCE_LEN  = {MIN_SILENCE_LEN} ms")
    print(f"   • MERGE_TOLERANCE  = {MERGE_TOLERANCE} ms")
    print(f"   • KEEP_SILENCE     = {KEEP_SILENCE} ms")
    print(f"   • END_PADDING      = {END_PADDING} ms\n")

    print("Détection des plages non silencieuses...")
    nonsilent_ranges = silence.detect_nonsilent(
        audio,
        min_silence_len=MIN_SILENCE_LEN,
        silence_thresh=SILENCE_THRESH
    )

    if not nonsilent_ranges:
        print("Aucun segment détecté.")
        return None

    print(f"{len(nonsilent_ranges)} segments initiaux détectés.")

    merged_ranges = []
    current_start, current_end = nonsilent_ranges[0]

    for start, end in nonsilent_ranges[1:]:
        silence_gap = start - current_end
        seg_duration = end - start
        should_merge = False

        if silence_gap <= MERGE_TOLERANCE:
            should_merge = True
        elif INTELLIGENT_MERGE:
            prev_duration = current_end - current_start
            if silence_gap < 4000 and (prev_duration < 7000 or seg_duration < 7000):
                should_merge = True

        if should_merge:
            current_end = end
        else:
            merged_ranges.append((current_start, current_end))
            current_start, current_end = start, end

    merged_ranges.append((current_start, current_end))
    print(f"{len(merged_ranges)} segments après fusion intelligente.\n")

    exported = 0
    csv_data = []

    for i, (start, end) in enumerate(merged_ranges, start=1):
        start_padded = max(0, start - KEEP_SILENCE)
        end_padded = min(len(audio), end + END_PADDING)

        segment = audio[start_padded:end_padded]
        if len(segment) < MIN_SEGMENT_DURATION:
            continue

        filename_base = f"{prefix}-Q{i}.{format}"
        filename_path = os.path.join(output_dir, filename_base)
        
        segment.export(filename_path, format=format)
        print(f"Q{i} — {len(segment)/1000:.2f}s → {filename_path}")
        
        csv_data.append([filename_base, start_padded, end_padded])
        exported += 1

    TIMESTAMP_FILE = os.path.join(output_dir, "timestamps_bruts.csv")
    with open(TIMESTAMP_FILE, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['nom_segment', 'start_ms', 'end_ms'])
            writer.writerows(csv_data)
        
    return TIMESTAMP_FILE