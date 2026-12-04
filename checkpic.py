import pickle

with open(r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset\char_vocab.pkl", "rb") as f:
    char_vocab = pickle.load(f)

print("Full char vocab:")
for k, v in char_vocab.items():
    print(v, "->", repr(k))