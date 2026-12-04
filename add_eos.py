import pickle
import shutil

# Run this ONCE, right before you retrain. It adds a real end-of-caption
# token to char_vocab.pkl so the model can learn to stop.
#
# After it runs, the old saved_models/*.pth files no longer match the
# vocabulary size (47 -> 48) and will not load, so retrain straight away.

path = r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset\char_vocab.pkl"

with open(path, "rb") as f:
    vocab = pickle.load(f)

if "<EOS>" in vocab:

    print("char_vocab.pkl already has <EOS> at index", vocab["<EOS>"], "- nothing to do.")

else:

    backup = path.replace(".pkl", "_backup_47.pkl")
    shutil.copy(path, backup)
    print("Backup of the original saved to:", backup)

    vocab["<EOS>"] = max(vocab.values()) + 1

    with open(path, "wb") as f:
        pickle.dump(vocab, f)

    print("Added <EOS> at index", vocab["<EOS>"])
    print("New vocabulary size:", len(vocab))