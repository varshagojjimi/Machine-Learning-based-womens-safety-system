"""Re-train the audio / vision models on REAL data.

Audio : --audio-dir  DIR  with sub-folders  distress/  (screams, cries for help)  and  normal/   (*.wav)
Video : --video-dir  DIR  with sub-folders  violence/ and nonviolence/            (*.mp4/*.avi)
        e.g. RWF-2000, Real-Life Violence Situations, Hockey Fights
Motion: use app.modules.motion.train_from_arrays(X, y) with features from SisFall / UP-Fall
        (class ids: 0 normal, 1 running, 2 fall, 3 struggle).

Example:
    python -m training.train_real --audio-dir data/audio --video-dir data/video
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from app import config
from app.modules import audio, vision


def load_wav(p):
    sr, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if x.dtype != np.float32 or np.abs(x).max() > 1.5:
        x = x / (np.abs(x).max() + 1e-9)
    if sr != audio.SR:
        x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * audio.SR / sr)), np.arange(len(x)), x)
    return x.astype(np.float32)


def train_audio(root):
    X, y = [], []
    win = int(audio.SR * config.AUDIO_WINDOW_SEC)
    for label, folder in ((1, "distress"), (0, "normal")):
        for f in sorted(Path(root, folder).glob("*.wav")):
            x = load_wav(f)
            for k in range(0, max(1, len(x) - win + 1), win):
                X.append(audio.extract_features(x[k:k + win]))
                y.append(label)
    print(f"audio windows: {len(y)}  (distress={sum(y)})")
    audio.train_from_arrays(np.array(X), np.array(y))


def train_video(root):
    X, y = [], []
    for label, folder in ((1, "violence"), (0, "nonviolence")):
        for f in sorted(list(Path(root, folder).glob("*.mp4")) + list(Path(root, folder).glob("*.avi"))):
            for w in vision.video_file_to_windows(f):
                X.append(vision.extract_features(w))
                y.append(label)
    print(f"video windows: {len(y)}  (violent={sum(y)})")
    vision.train_from_arrays(np.array(X), np.array(y))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir")
    ap.add_argument("--video-dir")
    a = ap.parse_args()
    if a.audio_dir:
        train_audio(a.audio_dir)
    if a.video_dir:
        train_video(a.video_dir)
