import pickle
import os

paths = [
    r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset\char_vocab.pkl",
    r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset\word_vocab.pkl",
]

for path in paths:
    print("=" * 50)
    print("Checking:", path)

    if not os.path.exists(path):
        print("  -> FILE DOES NOT EXIST at this path")
        continue

    size = os.path.getsize(path)
    print("  -> File size:", size, "bytes")

    if size < 50:
        print("  -> WARNING: File is very small, likely empty/corrupted")
        continue

    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        print("  -> Loaded successfully!")
        print("  -> Type:", type(data))
        print("  -> Length:", len(data))
        print("  -> Sample items:", list(data.items())[:5] if isinstance(data, dict) else data[:5])
    except Exception as e:
        print("  -> FAILED TO LOAD:", type(e).__name__, "-", e)