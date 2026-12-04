import random
from pathlib import Path
import cv2
import pandas as pd
from ml.common import DATA, LABELS

random.seed(42)
rows = []
for folder in ["train", "test"]:
    for label, name in enumerate(LABELS):
        files = sorted((DATA / folder / name).glob("*"))
        random.shuffle(files)
        for i, f in enumerate(files):
            if folder == "test":
                usage = "PrivateTest"
            else:  # hold out 10% of each class for validation
                usage = "PublicTest" if i < len(files) // 10 else "Training"
            if i % 1000 == 0: print(folder, name, i, "of", len(files), flush=True)
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (48, 48))
            rows.append((label, " ".join(map(str, img.flatten())), usage))
    
pd.DataFrame(rows, columns=["emotion", "pixels", "Usage"]).to_csv(DATA / "fer2013.csv", index=False)
print(pd.Series([r[2] for r in rows]).value_counts())