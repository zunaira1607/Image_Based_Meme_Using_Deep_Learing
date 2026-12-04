import torch
import pickle
from PIL import Image
from torchvision import transforms

from models.encoder import EncoderCNN
from models.lstm_decoder import DecoderLSTM

# ==========================
# Device
# ==========================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using Device:", device)

# ==========================
# Load Vocabulary
# ==========================

with open(
    r"C:\\Users\\User\\OneDrive\\Desktop\\Image based meme generator\\Dataset\\word_vocab.pkl",
    "rb"
) as f:
    vocab = pickle.load(f)

reverse_vocab = {
    v: k for k, v in vocab.items()
}

VOCAB_SIZE = len(vocab)

print("Vocabulary Size:", VOCAB_SIZE)

# ==========================
# Load Models
# ==========================

encoder = EncoderCNN(
    embed_size=512
).to(device)

decoder = DecoderLSTM(
    embed_size=512,
    hidden_size=512,
    vocab_size=VOCAB_SIZE
).to(device)

encoder.load_state_dict(
    torch.load(
        "C:\\Users\\User\\OneDrive\\Desktop\\Image based meme generator\\saved_models\\encoder_lstm_word.pth",
        map_location=device
    )
)

decoder.load_state_dict(
    torch.load(
        "C:\\Users\\User\\OneDrive\\Desktop\\Image based meme generator\\saved_models\\lstm_word.pth",
        map_location=device
    )
)

encoder.eval()
decoder.eval()

print("Models Loaded")

# ==========================
# Image Transform
# ==========================

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

# ==========================
# Image Path
# ==========================

image_path = input(
    "Enter image path: "
)

image = Image.open(
    image_path
).convert("RGB")

image = transform(
    image
)

image = image.unsqueeze(0)

image = image.to(device)

# ==========================
# Generate Caption
# ==========================

with torch.no_grad():

    features = encoder(
        image
    )

    tokens = decoder.generate(
        features
    )

# ==========================
# Decode
# ==========================

words = []

for token in tokens:

    if token not in reverse_vocab:
        continue

    word = reverse_vocab[token]

    if word in [
        "<PAD>",
        "<SOS>"
    ]:
        continue

    if word == "<EOS>":
        break

    words.append(word)

caption = " ".join(words)

print("\nGenerated Caption:")
print(caption)