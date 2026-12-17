import csv
import os
import subprocess
from moviepy import VideoFileClip

def cut_video_from_csv(video_path, csv_path, output_dir, prefix, export_format="mp4"):
    MIN_GOOD_SIZE_BYTES = 10_000
    os.makedirs(output_dir, exist_ok=True)
    
    # Vérification FFmpeg
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except Exception:
        print("ERREUR CRITIQUE : FFmpeg n'est pas détecté sur le système.")
        return

    # Vérification Vidéo
    try:
        video = VideoFileClip(video_path)
        video_duration = float(video.duration)
        video.close()
    except Exception as e:
        print(f"ERREUR : Impossible de lire la vidéo source '{video_path}'. Détails : {e}")
        return

    segments = []
    
    # Lecture CSV
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 3:
                    try:
                        nom_segment = row[0]
                        start_ms = int(row[1])
                        end_ms = int(row[2])
                        segments.append((nom_segment, start_ms, end_ms))
                    except ValueError:
                        continue
    except Exception as e:
        print(f"ERREUR : Problème de lecture du CSV '{csv_path}'. Détails : {e}")
        return

    def run_cmd(cmd):
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return proc.returncode
        except Exception:
            return 1

    print(f"Démarrage du découpage vidéo pour {len(segments)} segments...")

    

    for i, (nom_segment, start_ms, end_ms) in enumerate(segments, start=1):
        # Utilisation du préfixe passé en paramètre pour le nommage
        output_filename = f"{prefix}-Q{i}.{export_format}"
        output_path = os.path.join(output_dir, output_filename)

        start_sec = start_ms / 1000.0
        end_sec = min(end_ms / 1000.0, video_duration)

        if end_sec <= start_sec or start_sec >= video_duration:
            continue

        duration = end_sec - start_sec

        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        
        # Tentative 1 : Copie rapide (Stream copy)
        cmd_copy = [
            "ffmpeg", "-y",
            "-ss", f"{start_sec:.6f}",
            "-to", f"{end_sec:.6f}",
            "-i", video_path,
            "-c", "copy",
            output_path
        ]
        rc = run_cmd(cmd_copy)

        # Vérification et repli sur réencodage si nécessaire
        size = os.path.getsize(output_path) if os.path.exists(output_path) else 0
        if rc != 0 or size < MIN_GOOD_SIZE_BYTES:
            cmd_reencode = [
                "ffmpeg", "-y",
                "-ss", f"{start_sec:.6f}",
                "-i", video_path,
                "-t", f"{duration:.6f}",
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "23",
                "-c:a", "aac",
                "-b:a", "128k",
                output_path
            ]
            run_cmd(cmd_reencode)
    
    print(f"Découpage vidéo terminé dans : {output_dir}")