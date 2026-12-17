import os
import sys
import subprocess
from moviepy import VideoFileClip

def extract_audio_from_video(input_path, output_dir=None, output_format="mp3"):
    """
    Extrait l'audio via FFmpeg (subprocess) pour une robustesse maximale.
    Compatible avec la structure du projet et MoviePy 2.0.
    """
    if not os.path.exists(input_path):
        print(f"Erreur : Le fichier {input_path} n'existe pas.")
        return None

    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except Exception:
        print("Erreur critique : FFmpeg n'est pas détecté.")
        sys.exit(1)

    filename = os.path.basename(input_path)
    name, ext = os.path.splitext(filename)
    
    if ext.lower() in ['.mp3', '.wav', '.aac', '.m4a']:
        print(f"Le fichier {filename} est déjà un audio.")
        return input_path

    if output_dir is None:
        output_dir = os.path.dirname(input_path)
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{name}.{output_format}")

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path, 
        "-vn", 
        "-loglevel", "error"  
    ]

    if output_format == "mp3":
        cmd.extend(["-c:a", "libmp3lame", "-q:a", "2"])
    elif output_format == "wav":
        cmd.extend(["-c:a", "pcm_s16le"])
    else:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])

    cmd.append(output_path)

    print(f"Extraction audio (FFmpeg) : {filename} -> {os.path.basename(output_path)}...")
    
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return output_path
    
    except subprocess.CalledProcessError as e:
        print(f"Erreur FFmpeg lors de l'extraction : {e}")
        return None
    except Exception as e:
        print(f"Erreur générale : {e}")
        return None