import os, subprocess, sys
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

DOWNLOAD_DIR = Path("downloads")
SCOPES = ["https://www.googleapis.com/auth/drive.file"]

def download_video(video_url: str) -> Path:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = ["yt-dlp"]
    cookie_file = os.environ.get("YT_COOKIE_FILE")
    if cookie_file and Path(cookie_file).exists():
        cmd.extend(["--cookies", cookie_file])
    cmd.extend([
        "-f", "bv*+ba/b",
        "--merge-output-format", "mp4",
        "--windows-filenames",
        "-o", str(DOWNLOAD_DIR / "%(title).80s [%(id)s].%(ext)s"),
        "--print", "after_move:filepath",
        video_url,
    ])
    print(f"[1/4] Downloading: {video_url}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("yt-dlp stdout:\n" + res.stdout, file=sys.stderr)
        print("yt-dlp stderr:\n" + res.stderr, file=sys.stderr)
        raise RuntimeError(f"yt-dlp exited with code {res.returncode}")
    video_path = Path([l.strip() for l in res.stdout.splitlines() if l.strip()][-1])
    print(f"      Saved: {video_path.name}")
    return video_path

def extract_pcm_audio(video_path: Path) -> np.ndarray:
    print("[2/4] Extracting 16kHz mono PCM audio...")
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-threads", "0", "-i", str(video_path), "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)

def transcribe_audio(audio: np.ndarray, video_path: Path) -> Path:
    print("[3/4] Transcribing with faster-whisper...")
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio, beam_size=5, vad_filter=True)
    transcript_path = video_path.with_suffix(".txt")
    transcript_path.write_text("\n".join(s.text.strip() for s in segments if s.text.strip()) + "\n", encoding="utf-8")
    print(f"      Saved: {transcript_path.name}")
    return transcript_path

def upload_to_drive(files: list[tuple[Path, str]]) -> None:
    folder_id = os.environ["GDRIVE_FOLDER_ID"]
    creds = Credentials(
        token=None,
        refresh_token=os.environ["GDRIVE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["GDRIVE_CLIENT_ID"],
        client_secret=os.environ["GDRIVE_CLIENT_SECRET"],
        scopes=SCOPES,
    )
    service = build("drive", "v3", credentials=creds)
    for path, mime in files:
        print(f"[4/4] Uploading {path.name}...")
        uploaded = service.files().create(
            body={"name": path.name, "parents": [folder_id]},
            media_body=MediaFileUpload(str(path), mimetype=mime, resumable=True),
            fields="id, name",
        ).execute()
        print(f"      Uploaded: {uploaded['name']} (ID: {uploaded['id']})")

if __name__ == "__main__":
    vp = download_video(sys.argv[1].strip())
    tp = transcribe_audio(extract_pcm_audio(vp), vp)
    upload_to_drive([(vp, "video/mp4"), (tp, "text/plain")])
