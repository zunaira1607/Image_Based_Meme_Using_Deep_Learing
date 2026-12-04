import os
import sys
import pickle
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import transforms

# Project Root
sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

from dataset_loader import MemeDataset
from models.encoder import EncoderCNN
from models.transformer_decoder import TransformerDecoder

# ==========================
# Device
# ==========================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using Device:", device)

# ==========================
# Load Character Vocabulary
# ==========================

with open(
    r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset\char_vocab.pkl",
    "rb"
) as f:

    char_vocab = pickle.load(f)

VOCAB_SIZE = len(char_vocab)

MAX_LEN = 120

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
# Dataset
# ==========================

train_dataset = MemeDataset(
    csv_file=r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset\train.csv",
    image_dir=r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset\images\images",
    vocab=char_vocab,
    max_length=MAX_LEN,
    tokenizer_type="char",
    transform=transform
)

# NOTE: This limits training to only 100 samples out of the full
# dataset. Use for a quick smoke test only, then remove the Subset
# (or increase it substantially) and retrain on the full dataset.

TRAIN_SUBSET_SIZE = 100  # <-- increase this (or remove the Subset wrapper) for real training

train_dataset = Subset(
    train_dataset,
    range(TRAIN_SUBSET_SIZE)
)

print("Dataset Size:", len(train_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

# ==========================
# Models
# ==========================

encoder = EncoderCNN(
    embed_size=512
).to(device)

decoder = TransformerDecoder(
    embed_size=512,
    vocab_size=VOCAB_SIZE
).to(device)

# ==========================
# Loss
# ==========================

criterion = nn.CrossEntropyLoss(
    ignore_index=char_vocab["<PAD>"]
)

# ==========================
# Optimizer
# ==========================

# FIX: include the encoder's trainable parameters (embed + bn layers)
# alongside the decoder's. Previously only decoder.parameters() was
# passed, so the encoder's projection layer never learned anything
# and stayed at its random initialization throughout training.

trainable_params = (
    [p for p in encoder.parameters() if p.requires_grad]
    + list(decoder.parameters())
)

optimizer = torch.optim.Adam(
    trainable_params,
    lr=0.0005
)

# ==========================
# Training
# ==========================

epochs = 15

for epoch in range(epochs):

    print(f"\nEpoch [{epoch+1}/{epochs}]")

    encoder.train()
    decoder.train()

    total_loss = 0

    for batch_idx, (images, captions) in enumerate(train_loader):

        images = images.to(device)
        captions = captions.to(device)

        features = encoder(images)

        outputs = decoder(
            features,
            captions
        )

        outputs = outputs.reshape(
            -1,
            VOCAB_SIZE
        )

        targets = captions.reshape(-1)

        loss = criterion(
            outputs,
            targets
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 5 == 0:

            print(
                f"Batch {batch_idx+1}/{len(train_loader)} "
                f"Loss: {loss.item():.4f}"
            )

    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch Loss: {avg_loss:.4f}"
    )

# ==========================
# Save Models
# ==========================

os.makedirs(
    "saved_models",
    exist_ok=True
)

torch.save(
    encoder.state_dict(),
    "saved_models/encoder_transformer_char.pth"
)

torch.save(
    decoder.state_dict(),
    "saved_models/transformer_char.pth"
)

print("Training Complete")