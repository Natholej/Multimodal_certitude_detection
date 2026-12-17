import os, tempfile
import csv
from pydub import AudioSegment
from pyannote.audio import Pipeline
from pyannote.core import Annotation

INPUT_FILE = "Ali1.mp3"
OUT_DIR = "segments_by_turn/ali"
OUTPUT_PREFIX = "ali" 
PIPELINE_NAME = "pyannote/speaker-diarization-community-1"
HF_TOKEN = ""  

MERGE_TOLERANCE = 3.0   
MIN_RESPONSE_DURATION = 0.3 
PADDING = 0.1 

os.makedirs(OUT_DIR, exist_ok=True)

print(f"Chargement de l’audio : {INPUT_FILE}")
if not os.path.exists(INPUT_FILE):
    print(f"ERREUR : Le fichier {INPUT_FILE} est introuvable.")
    exit(1)

audio = AudioSegment.from_file(INPUT_FILE).set_frame_rate(16000).set_channels(1)
total_duration = len(audio) / 1000.0
print(f"Durée audio : {total_duration:.2f} secondes")

# Conversion WAV pour utilisation de pyannotte
with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
    tmp_path = tmp_wav.name
    audio.export(tmp_path, format="wav")

print("Lancement de la diarisation (cela peut prendre un moment)...")
try:
    pipeline = Pipeline.from_pretrained(PIPELINE_NAME, token=HF_TOKEN) if HF_TOKEN else Pipeline.from_pretrained(PIPELINE_NAME)
    
    output = pipeline(tmp_path)
    
except Exception as e:
    print(f"ERREUR CRITIQUE lors de l'exécution du pipeline : {e}")
    try: os.remove(tmp_path)
    except: pass
    exit(1)

def extract_annotation(output):
    if isinstance(output, Annotation):
        return output
    
    if isinstance(output, tuple):
        for item in output:
            if isinstance(item, Annotation):
                return item
                
    for attr in ["annotation", "diarization", "speaker_diarization"]:
        if hasattr(output, attr):
            candidate = getattr(output, attr)
            if isinstance(candidate, Annotation):
                return candidate

    raise RuntimeError("Impossible de trouver un objet 'Annotation' valide dans la sortie.")

try:
    annotation = extract_annotation(output)
except RuntimeError as e:
    print(str(e))
    exit(1)

durations = {}
for turn, _, speaker in annotation.itertracks(yield_label=True):
    durations.setdefault(str(speaker), 0.0)
    durations[str(speaker)] += (turn.end - turn.start)

if not durations:
    print("Aucun locuteur détecté (le fichier est peut-être vide ou trop bruité ?).")
    exit()

main_speaker = max(durations.items(), key=lambda x: x[1])[0]
print(f"Locuteur principal identifié : {main_speaker}")

raw_segments = []
for turn, _, speaker in annotation.itertracks(yield_label=True):
    if str(speaker) == main_speaker:
        raw_segments.append((turn.start, turn.end))

raw_segments.sort(key=lambda x: x[0])
print(f"{len(raw_segments)} segments détectés avant fusion.")

merged_segments = []
if raw_segments:
    current_start, current_end = raw_segments[0]
    for next_start, next_end in raw_segments[1:]:
        gap = next_start - current_end
        if gap <= MERGE_TOLERANCE:
            current_end = max(current_end, next_end)
        else:
            merged_segments.append((current_start, current_end))
            current_start, current_end = next_start, next_end
    merged_segments.append((current_start, current_end))

print(f"→ Fusionnés en {len(merged_segments)} blocs.")

csv_rows = []
final_stats_durations = [] 
print("\n--- EXPORTATION ---")
for i, (start, end) in enumerate(merged_segments, start=1):
    duration = end - start
    if duration < MIN_RESPONSE_DURATION:
        continue

    pad_start = max(0, start - PADDING)
    pad_end = min(total_duration, end + PADDING)
    
    start_ms = int(pad_start * 1000)
    end_ms = int(pad_end * 1000)
    
    clip = audio[start_ms:end_ms]
    
    final_duration = pad_end - pad_start
    
    final_stats_durations.append(final_duration)
    
    filename = f"{OUTPUT_PREFIX}-Q{i}.mp3"
    
    full_path = os.path.join(OUT_DIR, filename)
    
    clip.export(full_path, format="mp3", bitrate="192k")
    csv_rows.append([filename, start_ms, end_ms])
    print(f"Exporté : {filename} ({final_duration:.2f}s)")

csv_path = os.path.join(OUT_DIR, "timestamps_bruts.csv")
with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["Filename", "Start_ms", "End_ms"])
    writer.writerows(csv_rows)

print(f"CSV généré : {csv_path}")

print("\n" + "="*40)
print(f" RAPPORT STATISTIQUE : {main_speaker}")
print("="*40)

if final_stats_durations:
    nb_segments = len(final_stats_durations)
    total_exported_duration = sum(final_stats_durations)
    avg_duration = total_exported_duration / nb_segments
    min_duration = min(final_stats_durations)
    max_duration = max(final_stats_durations)
    percent_kept = (total_exported_duration / total_duration) * 100

    print(f"Audio total origine  : {total_duration:.2f} s")
    print(f"Temps parole gardé   : {total_exported_duration:.2f} s ({percent_kept:.1f}%)")
    print("-" * 40)
    print(f"Nombre de segments   : {nb_segments}")
    print(f"Durée Moyenne        : {avg_duration:.2f} s")
    print(f"Durée Médiane (est.) : {sorted(final_stats_durations)[nb_segments//2]:.2f} s")
    print(f"Plus court           : {min_duration:.2f} s")
    print(f"Plus long            : {max_duration:.2f} s")
else:
    print("Aucun segment n'a été exporté.")
print("="*40 + "\n")

try: os.remove(tmp_path)
except: pass