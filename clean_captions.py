import os
import re
import sys
import pickle

import pandas as pd

# ==========================
# How to run
# ==========================
#
#   python clean_captions.py
#
# Reads   <Dataset>/train.csv  and  <Dataset>/test.csv
# Writes  <Dataset>/train_clean.csv  and  <Dataset>/test_clean.csv
# (your original files are never changed)
#
# Both files get the SAME text cleaning, so training and evaluation use the
# same caption rules. The one difference: the "same caption on many images"
# limit only applies to training, because it exists to stop the model
# learning one stock caption. The test set is left unbalanced on purpose.
#
# lstm_char.py uses train_clean.csv and metrics.py uses test_clean.csv
# automatically when they exist.
#
# Optional: pass a different Dataset folder as the first argument.

DEFAULT_BASE = r"C:\Users\User\OneDrive\Desktop\Image based meme generator\Dataset"

BASE = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BASE

IMAGE_DIR = os.path.join(BASE, "images", "images")

with open(os.path.join(BASE, "config.pkl"), "rb") as f:

    config = pickle.load(f)

# ==========================
# Rules (change these if you like)
# ==========================

# The training code truncates captions at max_char_len and then adds an
# end token, so a caption must be at least one character shorter than
# that to be kept whole. Longer ones would be cut off mid-sentence.
MAX_TOTAL_LEN = config["max_char_len"] - 1

MIN_TEXT_LEN = 10

# Share of characters that must be letters or spaces. Lower than this
# usually means garbled text or long number strings.
MIN_LETTER_RATIO = 0.75

# Training only: keep at most this many copies of any one caption.
MAX_DUPLICATES = 3

# Website names, links, handles and similar watermark text are removed
# from the caption. The rest of the caption is kept.
URL_RE = re.compile(
    r"\b(?:https?://\S+|www\.\S+|[a-z0-9][a-z0-9-]*\.(?:com|net|org|co|io|tv|me|info)\b\S*)"
)

HANDLE_RE = re.compile(r"@\w+")

ANON_RE = re.compile(r"\banon\s*\d+\b")

SITE_RE = re.compile(
    r"\b(?:memecenter|imgflip|ifunny|9gag|quickmeme|memegenerator|mematic)\b"
)


def clean_file(in_csv, out_csv, limit_duplicates):

    df = pd.read_csv(in_csv)

    print("=" * 56)
    print(f" {os.path.basename(in_csv)}  ->  {os.path.basename(out_csv)}")
    print("=" * 56)
    print("Rows read:", len(df))

    drops = {
        "image file missing": 0,
        "empty caption": 0,
        "too short": 0,
        "too long": 0,
        "mostly not letters": 0,
    }

    rows = []

    modified = []

    for _, row in df.iterrows():

        image = str(row["image"])

        if not os.path.exists(os.path.join(IMAGE_DIR, image)):

            drops["image file missing"] += 1

            continue

        caption = row["caption"]

        if not isinstance(caption, str) or not caption.strip():

            drops["empty caption"] += 1

            continue

        caption = caption.strip()

        body = caption[len("<SOS>"):] if caption.startswith("<SOS>") else caption

        original_body = " ".join(body.split())

        body = body.lower()

        body = URL_RE.sub(" ", body)

        body = HANDLE_RE.sub(" ", body)

        body = ANON_RE.sub(" ", body)

        body = SITE_RE.sub(" ", body)

        body = " ".join(body.split())

        if body != original_body.lower():

            modified.append((original_body, body))

        if len(body) < MIN_TEXT_LEN:

            drops["too short"] += 1

            continue

        full = "<SOS> " + body

        if len(full) > MAX_TOTAL_LEN:

            drops["too long"] += 1

            continue

        letters = sum(1 for c in body if c.isalpha() or c == " ")

        if letters / len(body) < MIN_LETTER_RATIO:

            drops["mostly not letters"] += 1

            continue

        rows.append({"image": image, "body": body, "caption": full})

    clean = pd.DataFrame(rows)

    if limit_duplicates:

        before = len(clean)

        if len(clean):

            clean = clean[clean.groupby("body").cumcount() < MAX_DUPLICATES]

        drops["repeated caption (over %d copies)" % MAX_DUPLICATES] = before - len(clean)

    clean = clean[["image", "caption"]]

    clean.to_csv(out_csv, index=False)

    print()
    print("Removed:")

    for reason, count in drops.items():

        print(f"  {reason:<38} {count}")

    print()
    print(f"Captions with website/handle text cleaned out: {len(modified)}")

    print(f"Kept {len(clean)} of {len(df)} rows ({100 * len(clean) / max(len(df), 1):.1f}%)")

    print("Saved:", out_csv)

    if len(modified):

        print()
        print("Examples of cleaned captions:")

        for before_text, after_text in modified[:3]:

            print("  before:", before_text[:110])

            print("  after: ", after_text[:110])

            print()

    if len(clean) < 0.5 * len(df):

        print("WARNING: more than half the rows were removed. "
              "Check the rules at the top of this file before using this file.")

    print()


clean_file(
    os.path.join(BASE, "train.csv"),
    os.path.join(BASE, "train_clean.csv"),
    limit_duplicates=True
)

test_csv = os.path.join(BASE, "test.csv")

if os.path.exists(test_csv):

    clean_file(
        test_csv,
        os.path.join(BASE, "test_clean.csv"),
        limit_duplicates=False
    )

else:

    print("No test.csv found in", BASE, "so only the training file was cleaned.")