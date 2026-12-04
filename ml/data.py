"""FER2013 / FER+ loading and RAVDESS actor-wise splits."""
import numpy as np
import pandas as pd
from .common import DATA, LABELS

SPLITS = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
# FER+ vote columns in our label order (contempt, unknown, NF are dropped)
FERPLUS = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]

def load_fer(ferplus=False):
    path = DATA / "fer2013.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. See README, 'Datasets'.")
    df = pd.read_csv(path)
    keep = np.ones(len(df), bool)
    y = df["emotion"].to_numpy().copy()
    if ferplus:
        votes = pd.read_csv(DATA / "fer2013new.csv")
        if len(votes) != len(df):
            raise SystemExit("fer2013new.csv rows do not match fer2013.csv")
        v = votes[FERPLUS].to_numpy()
        y = v.argmax(1)
        keep = v.max(1) > votes[FERPLUS + ["contempt", "unknown", "NF"]].to_numpy().sum(1) / 2
    x = np.stack([np.array(p.split(), "uint8").reshape(48, 48) for p in df["pixels"]])
    out = {}
    for usage, name in SPLITS.items():
        m = (df["Usage"] == usage).to_numpy() & keep
        out[name] = (x[m], y[m])
    return out

def actor_split(actor_id):
    """RAVDESS actors 1-24. No actor appears in two splits; each split is gender balanced."""
    if actor_id >= 21: return "test"
    if actor_id >= 17: return "val"
    return "train"

RAVDESS_CODES = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry",
                 "06": "fear", "07": "disgust", "08": "surprise"}  # 02 (calm) skipped

def ravdess_items(split):
    items = []
    for p in sorted((DATA / "ravdess").rglob("*.mp4")):
        parts = p.stem.split("-")
        # modality 01 (audio+video) only, so clips are not counted twice
        if len(parts) == 7 and parts[0] == "01" and parts[2] in RAVDESS_CODES:
            if actor_split(int(parts[6])) == split:
                items.append((p, LABELS.index(RAVDESS_CODES[parts[2]])))
    return items

def class_weights(y):
    counts = np.bincount(y, minlength=len(LABELS))
    return {i: float(len(y) / (len(LABELS) * max(c, 1))) for i, c in enumerate(counts)}
