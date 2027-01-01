import os, subprocess, tempfile
from urllib.parse import urlparse

import librosa
import numpy as np
import yt_dlp
from flask import Flask, jsonify, request, send_file
from scipy.ndimage import median_filter

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
HOSTS = ("youtube.com", "youtu.be", "tiktok.com", "instagram.com",
         "facebook.com", "fb.watch", "twitter.com", "x.com", "soundcloud.com")
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAX_SECONDS = 300


def build_templates():
    names, rows = [], []
    for suffix, steps in (("", (0, 4, 7)), ("m", (0, 3, 7))):
        for root in range(12):
            v = np.zeros(12)
            v[[(root + s) % 12 for s in steps]] = 1
            names.append(NOTES[root] + suffix)
            rows.append(v / np.linalg.norm(v))
    return names, np.array(rows)


def allowed(url):
    p = urlparse(url)
    host = (p.hostname or "").lower()
    return p.scheme in ("http", "https") and any(
        host == h or host.endswith("." + h) for h in HOSTS)


def download(url, folder):
    opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(folder, "audio.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "match_filter": yt_dlp.utils.match_filter_func(f"duration <=? {MAX_SECONDS}"),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    path = os.path.join(folder, "audio.wav")
    if not os.path.exists(path):
        raise ValueError("Audio tidak terunduh. Pastikan durasinya maksimal 5 menit.")
    return path, info.get("title", "Tanpa judul")


def detect(path):
    y, sr = librosa.load(path, sr=22050, mono=True, duration=MAX_SECONDS)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    frames = librosa.util.fix_frames(beats, x_min=0, x_max=chroma.shape[1])
    synced = librosa.util.sync(chroma, frames, aggregate=np.median, pad=False)
    synced = synced / (np.linalg.norm(synced, axis=0, keepdims=True) + 1e-9)
    names, templates = build_templates()
    scores = median_filter(templates @ synced, size=(1, 3))
    times = librosa.frames_to_time(frames[:-1], sr=sr)
    chords = []
    for i, t in enumerate(times):
        best = int(scores[:, i].argmax())
        name = names[best] if scores[best, i] > 0.5 else "-"
        if not chords or chords[-1]["chord"] != name:
            chords.append({"time": round(float(t), 2), "chord": name})
    return chords, round(float(np.atleast_1d(tempo)[0]))


@app.get("/")
def home():
    return send_file("index.html")


@app.post("/analyze")
def analyze():
    url = (request.get_json(silent=True) or {}).get("url", "").strip()
    if not allowed(url):
        return jsonify(error="Link tidak didukung. Tempel link YouTube, TikTok, Instagram, Facebook, X, atau SoundCloud."), 400
    try:
        with tempfile.TemporaryDirectory() as folder:
            path, title = download(url, folder)
            chords, tempo = detect(path)
    except Exception as e:
        app.logger.exception("analisis gagal")
        return jsonify(error=f"Gagal memproses: {e}"), 500
    return jsonify(title=title, tempo=tempo, chords=chords)


@app.post("/upload")
def upload():
    f = request.files.get("file")
    if not f:
        return jsonify(error="Pilih file audio atau video dulu."), 400
    try:
        with tempfile.TemporaryDirectory() as folder:
            src, wav = os.path.join(folder, "input"), os.path.join(folder, "audio.wav")
            f.save(src)
            subprocess.run(["ffmpeg", "-i", src, "-t", str(MAX_SECONDS), "-vn",
                            "-ac", "1", "-ar", "22050", wav],
                           check=True, capture_output=True, timeout=120)
            chords, tempo = detect(wav)
    except Exception:
        app.logger.exception("analisis file gagal")
        return jsonify(error="File tidak bisa diproses."), 500
    return jsonify(title=f.filename, tempo=tempo, chords=chords)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
