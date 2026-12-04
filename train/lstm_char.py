import os
import sys
import csv
import time
import pickle

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms

# ==========================
# How to run (from anywhere)
# ==========================
#
#   python lstm_char.py              -> 500 images, up to 10 epochs
#   python lstm_char.py 40 1         -> quick smoke test (about a minute)
#   python lstm_char.py 1660 25      -> 1660 images, up to 25 epochs
#   python lstm_char.py all 25       -> every training image, up to 25 epochs
#
# Uses Dataset/train_clean.csv when it exists (made by clean_captions.py),
# otherwise Dataset/train.csv.
#
# A set of images is held out for validation and never used for training.
# After every epoch the script reports the validation loss, and the model
# saved to saved_models/ is the epoch with the LOWEST validation loss, not
# just the last one. If validation loss stops improving for PATIENCE epochs
# in a row, training stops early.
#
# This file is expected to sit in a folder one level below the project
# root (next to your other training scripts). Models are always saved to
# <project root>/saved_models, whatever folder you run it from.

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(PROJECT_ROOT)

from dataset_loader import MemeDataset
from models.encoder import EncoderCNN
from models.lstm_decoder import DecoderLSTM

NUM_IMAGES = sys.argv[1] if len(sys.argv) > 1 else "2000"

EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 20

BATCH_SIZE = 32

LEARNING_RATE = 0.001

PATIENCE = 5

VAL_POOL = 300

SEED = 42

BASE = r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset"

SAVE_DIR = os.path.join(PROJECT_ROOT, "saved_models")

# ==========================
# Device
# ==========================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using Device:", device)

# ==========================
# Vocabulary and config
# ==========================

with open(os.path.join(BASE, "char_vocab.pkl"), "rb") as f:

    char_vocab = pickle.load(f)

with open(os.path.join(BASE, "config.pkl"), "rb") as f:

    config = pickle.load(f)

if "<EOS>" not in char_vocab:

    raise SystemExit(
        "char_vocab.pkl has no <EOS> token. "
        "Run add_eos_token.py once, then start training again."
    )

VOCAB_SIZE = len(char_vocab)

PAD = char_vocab["<PAD>"]

EOS = char_vocab["<EOS>"]

MAX_LEN = config["max_char_len"]

reverse_vocab = {
    v: k for k, v in char_vocab.items()
}

print("Vocabulary Size:", VOCAB_SIZE)

print("Max Length:", MAX_LEN)

# ==========================
# Dataset
# ==========================

clean_csv = os.path.join(BASE, "train_clean.csv")

raw_csv = os.path.join(BASE, "train.csv")

if os.path.exists(clean_csv):

    csv_file = clean_csv

else:

    csv_file = raw_csv

    print("Tip: run clean_captions.py first for cleaner training captions.")

print("Captions from:", os.path.basename(csv_file))

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

full_dataset = MemeDataset(
    csv_file=csv_file,
    image_dir=os.path.join(BASE, "images", "images"),
    vocab=char_vocab,
    max_length=MAX_LEN,
    tokenizer_type="char",
    transform=transform
)

total = len(full_dataset)

# A fixed shuffle (same seed every run) so the validation images are
# always the same ones and never overlap with the training images.

generator = torch.Generator().manual_seed(SEED)

order = torch.randperm(
    total,
    generator=generator
).tolist()

val_pool_size = min(VAL_POOL, total // 10)

val_pool = order[:val_pool_size]

train_pool = order[val_pool_size:]

count = (
    len(train_pool)
    if NUM_IMAGES == "all"
    else min(int(NUM_IMAGES), len(train_pool))
)

train_indices = train_pool[:count]

val_count = min(
    val_pool_size,
    max(16, count // 5)
)

val_indices = val_pool[:val_count]

print("Training images:", len(train_indices))

print("Validation images:", len(val_indices))

print("Max epochs:", EPOCHS)

# ==========================
# Encoder
# ==========================

encoder = EncoderCNN(
    embed_size=512
).to(device)

if not hasattr(encoder, "project"):

    raise SystemExit(
        "models/encoder.py is the old version. "
        "Copy the new encoder.py into models/ and run again."
    )

# ==========================
# Step 1: run the frozen ResNet50 ONCE over every image
# ==========================
#
# The ResNet backbone is frozen, so its output for a given image never
# changes. Computing it once and reusing it every epoch gives exactly the
# same training, in a fraction of the time.

def extract_features(indices, label):

    subset = Subset(
        full_dataset,
        indices
    )

    loader = DataLoader(
        subset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    pooled_list = []

    caption_list = []

    start = time.time()

    with torch.no_grad():

        for batch_idx, (images, captions) in enumerate(loader):

            images = images.to(device)

            pooled = encoder.resnet(images).reshape(
                images.size(0),
                -1
            )

            pooled_list.append(pooled.cpu())

            caption_list.append(captions)

            done = min((batch_idx + 1) * 16, len(subset))

            if (batch_idx + 1) % 10 == 0 or done == len(subset):

                print(
                    f"  {label}: {done}/{len(subset)} images "
                    f"({time.time() - start:.0f}s elapsed)",
                    flush=True
                )

    return torch.cat(pooled_list), torch.cat(caption_list)


print()
print("Step 1/2: extracting image features (runs once)")

encoder.eval()

train_pooled, train_captions = extract_features(
    train_indices,
    "training"
)

val_pooled, val_captions = extract_features(
    val_indices,
    "validation"
)

# ==========================
# Step 2: train the projection layer and the decoder
# ==========================

batch_size = min(BATCH_SIZE, len(train_pooled))

train_loader = DataLoader(
    TensorDataset(train_pooled, train_captions),
    batch_size=batch_size,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    TensorDataset(val_pooled, val_captions),
    batch_size=64,
    shuffle=False
)

decoder = DecoderLSTM(
    embed_size=512,
    hidden_size=512,
    vocab_size=VOCAB_SIZE
).to(device)

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD
)

# The encoder's trainable parts (projection + batch norm) must be in the
# optimizer too, otherwise they never learn. The ResNet backbone is frozen
# (requires_grad is False), so the filter leaves it out.

trainable_params = (
    [p for p in encoder.parameters() if p.requires_grad]
    + list(decoder.parameters())
)

optimizer = torch.optim.Adam(
    trainable_params,
    lr=LEARNING_RATE
)


def run_validation():

    encoder.eval()

    decoder.eval()

    loss_sum = 0.0

    correct = 0

    token_count = 0

    with torch.no_grad():

        for pooled, captions in val_loader:

            pooled = pooled.to(device)

            captions = captions.to(device)

            features = encoder.project(
                pooled
            )

            outputs = decoder(
                features,
                captions[:, :-1]
            )

            mask = captions != PAD

            logits = outputs[mask]

            targets = captions[mask]

            loss_sum += nn.functional.cross_entropy(
                logits,
                targets,
                reduction="sum"
            ).item()

            correct += (
                logits.argmax(dim=1) == targets
            ).sum().item()

            token_count += targets.numel()

    return loss_sum / token_count, correct / token_count


def decode(tokens):

    return "".join(
        reverse_vocab[t]
        for t in tokens
        if t in reverse_vocab
        and reverse_vocab[t] not in ("<PAD>", "<UNK>", "<EOS>")
    )


os.makedirs(
    SAVE_DIR,
    exist_ok=True
)

encoder_path = os.path.join(SAVE_DIR, "encoder_lstm_char.pth")

decoder_path = os.path.join(SAVE_DIR, "lstm_char.pth")

log_path = os.path.join(
    PROJECT_ROOT,
    "training_log.csv"
)

log_file = open(
    log_path,
    "w",
    newline=""
)

log_writer = csv.writer(log_file)

log_writer.writerow(
    ["epoch", "train_loss", "val_loss", "val_accuracy"]
)

print()
print("Step 2/2: training")

train_start = time.time()

best_val_loss = float("inf")

best_epoch = 0

epochs_without_improvement = 0

for epoch in range(EPOCHS):

    encoder.train()

    decoder.train()

    total_loss = 0

    for batch_idx, (pooled, captions) in enumerate(train_loader):

        pooled = pooled.to(device)

        captions = captions.to(device)

        features = encoder.project(
            pooled
        )

        outputs = decoder(
            features,
            captions[:, :-1]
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

        # Keeps long LSTM sequences from producing huge gradient steps
        torch.nn.utils.clip_grad_norm_(
            trainable_params,
            5.0
        )

        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

    val_loss, val_accuracy = run_validation()

    note = ""

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_epoch = epoch + 1

        epochs_without_improvement = 0

        # Only the best epoch is kept on disk
        torch.save(
            encoder.state_dict(),
            encoder_path
        )

        torch.save(
            decoder.state_dict(),
            decoder_path
        )

        note = "  <- best so far, saved"

    else:

        epochs_without_improvement += 1

    elapsed = time.time() - train_start

    remaining = elapsed / (epoch + 1) * (EPOCHS - epoch - 1)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}]  "
        f"train {train_loss:.4f}  "
        f"val {val_loss:.4f}  "
        f"val acc {val_accuracy * 100:.1f}%  "
        f"({elapsed / 60:.1f} min elapsed, "
        f"about {remaining / 60:.1f} min left)"
        f"{note}",
        flush=True
    )

    log_writer.writerow(
        [epoch + 1, train_loss, val_loss, val_accuracy]
    )

    log_file.flush()

    if epochs_without_improvement >= PATIENCE:

        print()
        print(
            f"Validation loss has not improved for {PATIENCE} epochs, "
            f"stopping early."
        )

        break

log_file.close()

# ==========================
# Quick look at what it learned
# ==========================

print()
print(
    f"Training finished. Best epoch: {best_epoch} "
    f"(validation loss {best_val_loss:.4f})"
)

print("Model saved to:", SAVE_DIR)

print("Loss per epoch saved to:", log_path)

# Reload the best epoch (the last epoch may have been worse)

encoder.load_state_dict(
    torch.load(encoder_path, map_location=device)
)

decoder.load_state_dict(
    torch.load(decoder_path, map_location=device)
)

encoder.eval()

decoder.eval()

print()
print("Captions for images the model never trained on:")

with torch.no_grad():

    for i in range(min(3, len(val_pooled))):

        features = encoder.project(
            val_pooled[i:i + 1].to(device)
        )

        tokens = decoder.generate(
            features,
            max_length=MAX_LEN,
            stop_token=EOS
        )

        print()
        print(f"  image {i + 1}")
        print(f"    real:      {decode(val_captions[i].tolist())[:120]!r}")
        print(f"    generated: {decode(tokens)[:120]!r}  ({len(tokens)} characters)")