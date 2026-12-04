"""Download face detector + HSEmotion model, and check datasets."""
import urllib.request
from .common import DATA, MODELS

ASSETS = {
    "yunet.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "hsemotion.onnx": "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx",
}

def main():
    for name, url in ASSETS.items():
        dest = MODELS / name
        if not dest.exists():
            print("Downloading", name)
            try:
                urllib.request.urlretrieve(url, dest)
            except Exception as e:
                dest.unlink(missing_ok=True)
                print(f"  failed ({e}). Download manually from {url}")
        if dest.exists() and dest.stat().st_size < 100_000:
            dest.unlink()
            print(f"  {name} was not a real model file; download manually from {url}")
    for f in ["fer2013.csv", "fer2013new.csv", "ravdess"]:
        print(f"{f:16} {'found' if (DATA / f).exists() else 'MISSING (see README)'}")

if __name__ == "__main__":
    main()
