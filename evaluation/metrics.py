import os
import sys
import json
import time
import math
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# Run this from your project root (the folder that contains models/ and saved_models/)
sys.path.append(os.path.abspath("."))

from dataset_loader import MemeDataset
from models.encoder import EncoderCNN
from models.lstm_decoder import DecoderLSTM

# ==========================
# Settings - adjust if needed
# ==========================

BASE = r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset"

# Uses test_clean.csv (made by clean_captions.py) when it exists, so evaluation
# follows the same caption rules as training. Otherwise the raw test.csv.
_clean = os.path.join(BASE, "test_clean.csv")
TEST_CSV = _clean if os.path.exists(_clean) else os.path.join(BASE, "test.csv")
CAPTIONS_CLEANED = os.path.basename(TEST_CSV) == "test_clean.csv"

print("Test captions from:", os.path.basename(TEST_CSV))
if not CAPTIONS_CLEANED:
    print("  (raw captions: run clean_captions.py for a fair comparison with training)")
IMAGE_DIR = os.path.join(BASE, "images", "images")
CHAR_VOCAB = os.path.join(BASE, "char_vocab.pkl")
CONFIG = os.path.join(BASE, "config.pkl")

# Usage: python evaluate_model.py [num_samples]
# Default is 50 for a quick first run. Use 200+ for the final numbers
# (generation is slow on CPU, so expect several minutes).
NUM_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 500
BATCH_SIZE = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# Load vocab, config, models
# ==========================

with open(CHAR_VOCAB, "rb") as f:
    char_vocab = pickle.load(f)

with open(CONFIG, "rb") as f:
    config = pickle.load(f)

MAX_LEN = config["max_char_len"]
VOCAB_SIZE = len(char_vocab)
PAD = char_vocab["<PAD>"]
reverse_vocab = {v: k for k, v in char_vocab.items()}

encoder = EncoderCNN(embed_size=512)
decoder = DecoderLSTM(embed_size=512, hidden_size=512, vocab_size=VOCAB_SIZE)

encoder.load_state_dict(torch.load("saved_models/encoder_lstm_char.pth", map_location=device))
decoder.load_state_dict(torch.load("saved_models/lstm_char.pth", map_location=device))

encoder.eval().to(device)
decoder.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

dataset = MemeDataset(
    csv_file=TEST_CSV,
    image_dir=IMAGE_DIR,
    vocab=char_vocab,
    max_length=MAX_LEN,
    tokenizer_type="char",
    transform=transform,
)
dataset = Subset(dataset, range(min(NUM_SAMPLES, len(dataset))))
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


# ==========================
# Helpers
# ==========================

def decode(tokens):
    text = "".join(
        reverse_vocab[t] for t in tokens
        if t in reverse_vocab and reverse_vocab[t] not in ("<PAD>", "<UNK>", "<EOS>")
    )
    if text.startswith("<SOS>"):
        text = text[len("<SOS>"):]
    return text.strip()


def edit_distance(a, b):
    """Levenshtein distance between two strings."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def word_prf(reference, generated):
    """Bag-of-words precision / recall / F1."""
    ref, gen = Counter(reference.split()), Counter(generated.split())
    overlap = sum((ref & gen).values())
    if overlap == 0:
        return 0.0, 0.0, 0.0
    p = overlap / sum(gen.values())
    r = overlap / sum(ref.values())
    return p, r, 2 * p * r / (p + r)


# METEOR needs the NLTK wordnet corpus; skip quietly if it is not available.
try:
    import nltk
    from nltk.translate.meteor_score import meteor_score

    try:
        from nltk.corpus import wordnet
        wordnet.ensure_loaded()
    except LookupError:
        # Not installed yet: try to download it once (needs internet)
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        from nltk.corpus import wordnet
        wordnet.ensure_loaded()

    HAS_METEOR = True
except Exception:
    HAS_METEOR = False

smooth = SmoothingFunction().method4
rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

# ==========================
# Run the evaluation
# ==========================

all_true, all_pred = [], []        # token level (teacher forced)
top5_hits, top5_total = 0, 0
loss_sum, loss_tokens = 0.0, 0

references, generated_list = [], []
per_sample = {k: [] for k in [
    "bleu1", "bleu2", "bleu3", "bleu4", "rouge1", "rouge2", "rougeL",
    "word_p", "word_r", "word_f1", "char_cer", "meteor", "exact",
]}

start_time = time.time()

with torch.no_grad():

    for images, captions in loader:

        images = images.to(device)
        captions = captions.to(device)

        features = encoder(images)

        # ---- 1) Teacher-forced token metrics (same alignment as training) ----
        logits = decoder(features, captions[:, :-1])

        n = min(logits.size(1), captions.size(1))
        logits = logits[:, :n]
        targets = captions[:, :n]

        mask = targets != PAD

        flat_logits = logits[mask]
        flat_targets = targets[mask]

        loss_sum += F.cross_entropy(flat_logits, flat_targets, reduction="sum").item()
        loss_tokens += flat_targets.numel()

        all_true.extend(flat_targets.cpu().tolist())
        all_pred.extend(flat_logits.argmax(dim=1).cpu().tolist())

        top5 = flat_logits.topk(min(5, VOCAB_SIZE), dim=1).indices
        top5_hits += (top5 == flat_targets.unsqueeze(1)).any(dim=1).sum().item()
        top5_total += flat_targets.numel()

        # ---- 2) Free-running generation metrics ----
        for i in range(images.size(0)):

            reference = decode(captions[i].cpu().tolist())
            generated = decode(decoder.generate(
                    features[i:i + 1],
                    max_length=MAX_LEN,
                    stop_token=char_vocab.get("<EOS>")
                ))

            references.append(reference)
            generated_list.append(generated)

            done = len(generated_list)
            elapsed = time.time() - start_time
            remaining = elapsed / done * (len(dataset) - done)
            print(
                f"  image {done}/{len(dataset)}  "
                f"({elapsed:.0f}s elapsed, about {remaining:.0f}s left)",
                flush=True
            )

            ref_w, gen_w = reference.split(), generated.split()

            for k, w in enumerate([(1, 0, 0, 0), (.5, .5, 0, 0), (1/3, 1/3, 1/3, 0), (.25, .25, .25, .25)], 1):
                per_sample[f"bleu{k}"].append(
                    sentence_bleu([ref_w], gen_w, weights=w, smoothing_function=smooth)
                    if gen_w else 0.0
                )

            r = rouge.score(reference, generated)
            per_sample["rouge1"].append(r["rouge1"].fmeasure)
            per_sample["rouge2"].append(r["rouge2"].fmeasure)
            per_sample["rougeL"].append(r["rougeL"].fmeasure)

            p, rc, f1 = word_prf(reference, generated)
            per_sample["word_p"].append(p)
            per_sample["word_r"].append(rc)
            per_sample["word_f1"].append(f1)

            per_sample["char_cer"].append(
                edit_distance(reference, generated) / max(len(reference), 1)
            )
            per_sample["exact"].append(float(reference == generated))

            if HAS_METEOR and gen_w:
                try:
                    per_sample["meteor"].append(meteor_score([ref_w], gen_w))
                except Exception:
                    pass

        # (progress is printed per image above)


# ==========================
# Aggregate
# ==========================

mean = lambda xs: float(np.mean(xs)) if len(xs) else None

acc = accuracy_score(all_true, all_pred)
p_w, r_w, f_w, _ = precision_recall_fscore_support(all_true, all_pred, average="weighted", zero_division=0)
p_m, r_m, f_m, _ = precision_recall_fscore_support(all_true, all_pred, average="macro", zero_division=0)

mean_loss = loss_sum / max(loss_tokens, 1)

counts = Counter(generated_list)
most_common_caption, most_common_n = counts.most_common(1)[0]

results = {
    "Model": "LSTM Character",
    "samples": len(generated_list),
    "captions_file": os.path.basename(TEST_CSV),
    "captions_cleaned": CAPTIONS_CLEANED,

    "token_level (teacher forced)": {
        "Accuracy": acc,
        "Top-5 Accuracy": top5_hits / max(top5_total, 1),
        "Precision (weighted)": p_w,
        "Recall (weighted)": r_w,
        "F1 (weighted)": f_w,
        "Precision (macro)": p_m,
        "Recall (macro)": r_m,
        "F1 (macro)": f_m,
        "Loss": mean_loss,
        "Perplexity": math.exp(mean_loss),
    },

    "n_gram_overlap": {
        "BLEU-1": mean(per_sample["bleu1"]),
        "BLEU-2": mean(per_sample["bleu2"]),
        "BLEU-3": mean(per_sample["bleu3"]),
        "BLEU-4": mean(per_sample["bleu4"]),
        "Corpus BLEU-4": corpus_bleu(
            [[r.split()] for r in references],
            [g.split() for g in generated_list],
            smoothing_function=smooth,
        ),
        "ROUGE-1": mean(per_sample["rouge1"]),
        "ROUGE-2": mean(per_sample["rouge2"]),
        "ROUGE-L": mean(per_sample["rougeL"]),
        "METEOR": mean(per_sample["meteor"]) if HAS_METEOR else None,
    },

    "word_level": {
        "Word Precision": mean(per_sample["word_p"]),
        "Word Recall": mean(per_sample["word_r"]),
        "Word F1": mean(per_sample["word_f1"]),
        "Exact Match": mean(per_sample["exact"]),
    },

    "character_level": {
        "Character Error Rate (lower is better)": mean(per_sample["char_cer"]),
    },

    "diversity": {
        "Unique captions": len(counts),
        "Uniqueness ratio": len(counts) / len(generated_list),
        "Most common caption share": most_common_n / len(generated_list),
        "Avg generated length (chars)": mean([len(g) for g in generated_list]),
        "Avg reference length (chars)": mean([len(r) for r in references]),
    },
}

# ==========================
# Report
# ==========================

print()
print("=" * 56)
print(f" EVALUATION over {results['samples']} test images")
print("=" * 56)

for section, values in results.items():
    if isinstance(values, dict):
        print()
        print(section.upper().replace("_", " "))
        for k, v in values.items():
            if v is None:
                print(f"  {k:<42} n/a (NLTK wordnet not installed)")
            elif isinstance(v, float):
                print(f"  {k:<42} {v:.4f}")
            else:
                print(f"  {k:<42} {v}")

if results["diversity"]["Uniqueness ratio"] < 0.1:
    print()
    print("WARNING: the model is producing (almost) the same caption for every image.")
    print(f"  Most common output: {most_common_caption!r}")

with open("evaluation_results.json", "w") as f:
    json.dump(results, f, indent=2)

pd.DataFrame({"reference": references, "generated": generated_list}).to_csv(
    "evaluation_samples.csv", index=False
)

print()
print("Saved evaluation_results.json and evaluation_samples.csv")