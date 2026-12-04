import sys
sys.path.insert(0, r"C:\Users\User\OneDrive\Desktop\Image based meme generator")

from models.lstm_decoder import DecoderLSTM

print("Methods on DecoderLSTM:")
for name in dir(DecoderLSTM):
    if not name.startswith("_"):
        print(" -", name)

print()
print("Has generate?", hasattr(DecoderLSTM, "generate"))

# Also print the actual source file being used, in case there are duplicate files
import models.lstm_decoder as m
print()
print("Loaded from:", m.__file__)