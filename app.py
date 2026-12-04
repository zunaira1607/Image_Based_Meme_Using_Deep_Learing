import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import pickle
from torchvision import transforms

from models.encoder import EncoderCNN
from models.lstm_decoder import DecoderLSTM
from models.transformer_decoder import TransformerDecoder

with open("C:\\Users\\User\\OneDrive\\Desktop\\Image based meme generator\\Dataset\\char_vocab.pkl", "rb") as f:
    char_vocab = pickle.load(f)

with open("C:\\Users\\User\\OneDrive\\Desktop\\Image based meme generator\\Dataset\\word_vocab.pkl", "rb") as f:
    word_vocab = pickle.load(f)

char_reverse_vocab = {v: k for k, v in char_vocab.items()}
word_reverse_vocab = {v: k for k, v in word_vocab.items()}

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


@st.cache_resource
def load_lstm_char():

    encoder = EncoderCNN(embed_size=512)

    decoder = DecoderLSTM(
        embed_size=512,
        hidden_size=512,
        vocab_size=len(char_vocab)
    )

    encoder.load_state_dict(
        torch.load(
            "saved_models/encoder_lstm_char.pth",
            map_location=device
        )
    )

    decoder.load_state_dict(
        torch.load(
            "saved_models/lstm_char.pth",
            map_location=device
        )
    )

    encoder.eval()
    decoder.eval()

    return encoder.to(device), decoder.to(device)


BLIP_NAME = "Salesforce/blip-image-captioning-base"


@st.cache_resource
def load_blip():

    # Imported here so the rest of the app still starts if the package
    # is missing. Install it with:  pip install transformers
    from transformers import BlipProcessor, BlipForConditionalGeneration

    processor = BlipProcessor.from_pretrained(BLIP_NAME)

    model = BlipForConditionalGeneration.from_pretrained(BLIP_NAME)

    model.eval()

    return processor, model.to(device)


def caption_with_blip(image):

    processor, model = load_blip()

    inputs = processor(
        images=image,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=4
        )

    return processor.decode(
        output[0],
        skip_special_tokens=True
    ).strip()


def render_meme(image, caption):

    """Draw the caption on the picture in classic meme style."""

    from PIL import ImageDraw, ImageFont

    img = image.copy()

    draw = ImageDraw.Draw(img)

    text = caption.upper()

    def load_font(size):

        for name in ("impact.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):

            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue

        return ImageFont.load_default()

    def wrap(font):

        lines, line = [], ""

        for word in text.split():

            trial = (line + " " + word).strip()

            if not line or draw.textlength(trial, font=font) <= img.width * 0.92:
                line = trial
            else:
                lines.append(line)
                line = word

        if line:
            lines.append(line)

        return lines

    size = max(20, img.width // 10)

    for _ in range(12):

        font = load_font(size)

        lines = wrap(font)

        if len(lines) * size * 1.15 <= img.height * 0.4 or size <= 12:
            break

        size = int(size * 0.85)

    y = img.height - len(lines) * size * 1.15 - img.height * 0.03

    for line in lines:

        x = (img.width - draw.textlength(line, font=font)) / 2

        draw.text(
            (x, y),
            line,
            font=font,
            fill="white",
            stroke_width=max(2, size // 14),
            stroke_fill="black"
        )

        y += size * 1.15

    return img


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def decode_char(tokens):

    text = ""

    for token in tokens:

        if token not in char_reverse_vocab:
            continue

        word = char_reverse_vocab[token]

        if word == "<EOS>":
            break

        if word == "<PAD>":
            continue

        text += word

    if "<EOS>" in text:
        text = text.split("<EOS>")[0]

    if text.startswith("<SOS>"):
        text = text[len("<SOS>"):]

    return text.strip()


def decode_word(tokens):

    words = []

    for token in tokens:

        if token in word_reverse_vocab:

            word = word_reverse_vocab[token]

            if word in ["<PAD>", "<SOS>"]:
                continue

            if word == "<EOS>":
                break

            words.append(word)

    return " ".join(words)


# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Edgy Humor",
    page_icon="😂",
    layout="wide"
)

# =====================================
# SESSION STATE
# =====================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

# =====================================
# THEME
# =====================================

st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;500;700&display=swap" rel="stylesheet">

<style>

:root{
    --ink:#17123A;
    --surface:#221A4E;
    --surface-2:#2C2266;
    --accent:#FF3D7F;
    --accent-2:#FFD166;
    --text:#EDE9FF;
    --muted:#A79FD6;
}

.stApp{
    background:
        radial-gradient(900px 500px at 15% -10%, #2C2266 0%, transparent 60%),
        radial-gradient(700px 400px at 90% 0%, #3A1B52 0%, transparent 55%),
        var(--ink);
    color:var(--text);
    font-family:'Inter', sans-serif;
}

section[data-testid="stSidebar"]{
    background:rgba(13,10,33,.85);
    border-right:1px solid rgba(255,255,255,.08);
}

section[data-testid="stSidebar"] *{
    color:var(--text) !important;
}

h1,h2,h3{
    color:var(--text);
    letter-spacing:-.01em;
}

.wordmark{
    font-family:'Anton', sans-serif;
    font-size:clamp(46px, 7vw, 84px);
    line-height:.92;
    text-transform:uppercase;
    color:var(--text);
    margin:0;
}

.wordmark span{
    color:var(--accent);
}

.tagline{
    color:var(--muted);
    font-size:17px;
    max-width:52ch;
    margin:14px 0 0 0;
}

.rule{
    height:3px;
    width:120px;
    background:var(--accent);
    margin:26px 0 34px 0;
    border-radius:2px;
}

.stat{
    background:var(--surface);
    border:1px solid rgba(255,255,255,.07);
    border-radius:14px;
    padding:20px 22px;
}

.stat-num{
    font-family:'Anton', sans-serif;
    font-size:38px;
    color:var(--accent-2);
    line-height:1;
}

.stat-label{
    color:var(--muted);
    font-size:13px;
    margin-top:8px;
}

.panel{
    background:var(--surface);
    border:1px solid rgba(255,255,255,.07);
    border-radius:16px;
    padding:26px 28px;
}

.caption-out{
    font-family:'Anton', sans-serif;
    font-size:clamp(28px, 4vw, 48px);
    line-height:1.08;
    text-transform:uppercase;
    text-align:center;
    color:#fff;
    background:var(--surface-2);
    border:2px solid var(--accent);
    border-radius:16px;
    padding:30px 26px;
    -webkit-text-stroke:1.5px #12102b;
    word-break:break-word;
}

.stButton>button{
    background:var(--accent);
    color:#fff;
    font-weight:700;
    font-size:15px;
    border:0;
    border-radius:10px;
    padding:12px 26px;
}

.stButton>button:hover{
    background:#ff5c93;
    color:#fff;
}

.stDownloadButton>button{
    background:transparent;
    color:var(--accent-2);
    border:1px solid var(--accent-2);
    border-radius:10px;
    font-weight:600;
}

div[data-testid="stFileUploader"]{
    background:var(--surface);
    border:1px dashed rgba(255,255,255,.22);
    border-radius:14px;
    padding:16px;
}

.stTextInput input{
    background:var(--surface-2);
    color:var(--text);
    border:1px solid rgba(255,255,255,.12);
    border-radius:10px;
}

.spec dt{
    font-family:'Anton', sans-serif;
    font-size:15px;
    letter-spacing:.04em;
    color:var(--accent-2);
    margin-top:18px;
}

.spec dd{
    margin:6px 0 0 0;
    color:var(--muted);
    font-size:15px;
}

#MainMenu, footer{visibility:hidden;}

</style>
""", unsafe_allow_html=True)


def masthead(sub):

    st.markdown(
        f"""
        <h1 class='wordmark'>Edgy<span>.</span><br>Humor</h1>
        <p class='tagline'>{sub}</p>
        <div class='rule'></div>
        """,
        unsafe_allow_html=True
    )


# =====================================
# SIDEBAR
# =====================================

st.sidebar.markdown(
    "<h2 style='font-family:Anton,sans-serif;"
    "text-transform:uppercase;font-size:26px;margin-bottom:2px;'>"
    "Edgy<span style='color:#FF3D7F'>.</span>Humor</h2>"
    "<p style='color:#A79FD6;font-size:13px;margin-top:0;'>"
    "Meme captioning from images</p>",
    unsafe_allow_html=True
)

if st.session_state.logged_in:
    st.sidebar.success(
        f"Signed in as {st.session_state.username}"
    )

page = st.sidebar.radio(
    "Go to",
    [
        "Home",
        "Sign in",
        "Make a meme",
        "Model results",
        "About"
    ]
)


# =====================================
# SIGN IN
# =====================================

def login_page():

    masthead("Sign in to use the generator.")

    col, _ = st.columns([1, 1])

    with col:

        username = st.text_input("Username")

        password = st.text_input("Password", type="password")

        if st.button("Sign in"):

            users = {
                "admin": "admin123",
                "student": "student123"
            }

            if username in users and users[username] == password:

                st.session_state.logged_in = True
                st.session_state.username = username

                st.success("Signed in.")
                st.balloons()

            else:

                st.error("Wrong username or password. Try again.")


# =====================================
# HOME
# =====================================

def home_page():

    masthead(
        "Upload any picture and a neural network writes the caption. "
        "A pretrained BLIP model is compared with an LSTM trained on memes."
    )

    stats = [
        ("6,992", "Images in dataset"),
        ("2", "Models compared"),
        ("BLIP", "Clearest captions"),
        ("4.6/5", "Survey rating"),
    ]

    cols = st.columns(4)

    for col, (num, label) in zip(cols, stats):

        with col:

            st.markdown(
                f"<div class='stat'><div class='stat-num'>{num}</div>"
                f"<div class='stat-label'>{label}</div></div>",
                unsafe_allow_html=True
            )

    st.write("")
    st.write("")

    left, right = st.columns([3, 2])

    with left:

        st.markdown(
            "<div class='panel'>"
            "<h3 style='margin-top:0'>How it works</h3>"
            "<p style='color:#A79FD6'>A frozen ResNet50 turns your image into a "
            "512-dimension feature vector. That vector seeds a decoder, which "
            "writes the caption one token at a time until it decides the line "
            "is finished.</p>"
            "<p style='color:#A79FD6'>BLIP is a vision-language model already "
            "trained on millions of pictures, so it describes a new image in a "
            "proper sentence. For comparison, an LSTM was trained on the meme "
            "dataset from scratch. With a few thousand images it learns the "
            "look of the text but not what the picture shows.</p>"
            "</div>",
            unsafe_allow_html=True
        )

    with right:

        st.markdown(
            "<div class='panel'>"
            "<h3 style='margin-top:0'>Start here</h3>"
            "<p style='color:#A79FD6'>Head to <b>Make a meme</b>, drop in a "
            "picture, and the caption appears below it.</p>"
            "</div>",
            unsafe_allow_html=True
        )


# =====================================
# MEME GENERATOR
# =====================================

def meme_generator_page():

    masthead("Drop in a picture. Get a caption back.")

    left, right = st.columns([1, 1])

    with left:

        model = st.selectbox(
            "Model",
            [
                "BLIP (pretrained)",
                "LSTM Character (my model)"
            ]
        )

        uploaded_file = st.file_uploader(
            "Picture",
            type=["jpg", "jpeg", "png"]
        )

        as_meme = st.checkbox(
            "Put the caption on the picture",
            value=True
        )

    if uploaded_file is None:

        with right:

            st.markdown(
                "<div class='panel' style='text-align:center;padding:48px 28px'>"
                "<div style='font-size:42px'>🖼️</div>"
                "<p style='color:#A79FD6;margin-bottom:0'>"
                "Your picture will show up here.</p></div>",
                unsafe_allow_html=True
            )

        return

    image = Image.open(uploaded_file).convert("RGB")

    with right:

        st.image(image, use_container_width=True)

    st.write("")

    if not st.button("Write a caption"):
        return

    try:

        if model.startswith("BLIP"):

            with st.spinner(
                "Writing a caption. The first time, the model downloads "
                "(about 1 GB), so this can take a few minutes."
            ):

                caption = caption_with_blip(image)

        else:

            image_tensor = transform(image).unsqueeze(0).to(device)

            encoder, decoder = load_lstm_char()

            with st.spinner("Thinking..."):

                with torch.no_grad():

                    features = encoder(image_tensor)

                    tokens = decoder.generate(
                        features,
                        stop_token=char_vocab.get("<EOS>")
                    )

            caption = decode_char(tokens)

        if len(caption.strip()) == 0:

            st.warning(
                "The model returned an empty caption. Try another picture."
            )

            return

        st.markdown(
            f"<div class='caption-out'>{caption}</div>",
            unsafe_allow_html=True
        )

        if as_meme:

            st.write("")

            meme = render_meme(image, caption)

            st.image(meme, use_container_width=True)

            import io

            buffer = io.BytesIO()

            meme.save(buffer, format="PNG")

            st.download_button(
                "Save meme as .png",
                buffer.getvalue(),
                file_name="meme.png",
                mime="image/png"
            )

        st.download_button(
            "Save caption as .txt",
            caption,
            file_name="caption.txt"
        )

    except ModuleNotFoundError as e:

        if "transformers" in str(e):

            st.error(
                "The transformers package is not installed. In the terminal, "
                "run:  pip install transformers   then restart the app."
            )

        else:

            st.error(f"Generation failed: {e}")

    except Exception as e:

        st.error(f"Generation failed: {e}")


# =====================================
# RESULTS
# =====================================

def lstm_results_section():

    results_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "evaluation_results.json"
    )

    if not os.path.exists(results_path):

        st.info(
            "No results yet. Run evaluate_model.py from the project "
            "folder, then reload this page."
        )

        return

    with open(results_path) as f:
        results = json.load(f)

    token = results["token_level (teacher forced)"]
    overlap = results["n_gram_overlap"]
    word = results["word_level"]
    chars = results["character_level"]
    diversity = results["diversity"]

    st.caption(
        f"{results['Model']}  ·  {results['samples']} test images"
    )

    tiles = [
        (f"{token['Accuracy'] * 100:.1f}%", "Character accuracy"),
        (f"{token['F1 (weighted)']:.3f}", "F1 (weighted)"),
        (f"{overlap['BLEU-4']:.3f}", "BLEU-4"),
        (f"{overlap['ROUGE-L']:.3f}", "ROUGE-L"),
        (f"{token['Perplexity']:.2f}", "Perplexity"),
    ]

    cols = st.columns(len(tiles))

    for col, (num, label) in zip(cols, tiles):

        with col:

            st.markdown(
                f"<div class='stat'><div class='stat-num'>{num}</div>"
                f"<div class='stat-label'>{label}</div></div>",
                unsafe_allow_html=True
            )

    st.write("")

    plt.rcParams.update({
        "figure.facecolor": "#221A4E",
        "axes.facecolor": "#221A4E",
        "axes.edgecolor": "#5B4FA8",
        "axes.labelcolor": "#EDE9FF",
        "text.color": "#EDE9FF",
        "xtick.color": "#A79FD6",
        "ytick.color": "#A79FD6",
        "grid.color": "#3A2F73",
        "font.size": 10,
    })

    def bar_chart(title, values, color):

        items = {k: v for k, v in values.items() if v is not None}

        fig, ax = plt.subplots(figsize=(5.2, 3.6))

        bars = ax.bar(
            list(items.keys()),
            list(items.values()),
            color=color,
            width=.55
        )

        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=.3)
        ax.set_axisbelow(True)
        ax.bar_label(bars, fmt="%.2f", color="#EDE9FF", fontsize=8, padding=2)

        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)

        fig.tight_layout()

        st.subheader(title)
        st.pyplot(fig)

    left, right = st.columns(2)

    with left:

        bar_chart(
            "Character prediction",
            {
                "Accuracy": token["Accuracy"],
                "Top-5 accuracy": token["Top-5 Accuracy"],
                "Precision": token["Precision (weighted)"],
                "Recall": token["Recall (weighted)"],
                "F1": token["F1 (weighted)"],
            },
            "#FF3D7F"
        )

    with right:

        bar_chart(
            "Generated caption overlap",
            overlap,
            "#FFD166"
        )

    def metric_table(values):

        return pd.DataFrame({
            "Metric": list(values.keys()),
            "Score": [
                "n/a" if v is None
                else (f"{v:.4f}" if isinstance(v, float) else str(v))
                for v in values.values()
            ],
        })

    st.write("")
    st.subheader("Full results")

    left, right = st.columns(2)

    with left:

        st.markdown("**Character prediction**")
        st.dataframe(metric_table(token), hide_index=True, use_container_width=True)

        st.markdown("**Word level**")
        st.dataframe(metric_table(word), hide_index=True, use_container_width=True)

        st.markdown("**Character level**")
        st.dataframe(metric_table(chars), hide_index=True, use_container_width=True)

    with right:

        st.markdown("**Caption overlap**")
        st.dataframe(metric_table(overlap), hide_index=True, use_container_width=True)

        st.markdown("**Diversity**")
        st.dataframe(metric_table(diversity), hide_index=True, use_container_width=True)

    st.write("")

    st.markdown(
        "<div class='panel'>"
        "<h3 style='margin-top:0'>Reading these scores</h3>"
        "<p style='color:#A79FD6'>Character prediction scores how well the model "
        "guesses each next character when it is given the true previous ones. "
        "Caption overlap scores the captions it writes on its own, compared with "
        "the real caption, so it is the stricter test.</p>"
        "<p style='color:#A79FD6;margin-bottom:0'>Diversity shows how many "
        "different captions came out across the test images.</p>"
        "</div>",
        unsafe_allow_html=True
    )


def training_section():

    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "training_log.csv"
    )

    if not os.path.exists(path):

        st.info(
            "No training log yet. Train the model with lstm_char.py, which "
            "writes training_log.csv to the project folder, then reload this page."
        )

        return

    log = pd.read_csv(path)

    needed = {"epoch", "train_loss", "val_loss", "val_accuracy"}

    if not needed.issubset(log.columns):

        st.warning(
            "training_log.csv comes from an older version of the training "
            "script and has no validation accuracy. Train again with the "
            "current lstm_char.py to get it."
        )

        return

    # The saved model is the epoch with the lowest validation loss
    best = log.loc[log["val_loss"].idxmin()]

    last = log.iloc[-1]

    best_epoch = int(best["epoch"])

    total_epochs = int(last["epoch"])

    app_dir = os.path.dirname(os.path.abspath(__file__))

    # Test accuracy comes from evaluate_model.py (metrics.py)
    test_accuracy = None

    test_cleaned = None

    test_path = os.path.join(app_dir, "evaluation_results.json")

    if os.path.exists(test_path):

        with open(test_path) as f:
            test_results = json.load(f)

        test_accuracy = test_results.get(
            "token_level (teacher forced)", {}
        ).get("Accuracy")

        test_cleaned = test_results.get("captions_cleaned")

    # Caption-to-picture fit comes from compare_models.py
    fit = None

    fit_path = os.path.join(app_dir, "comparison_results.json")

    if os.path.exists(fit_path):

        with open(fit_path) as f:
            fit = json.load(f)["models"].get(
                "LSTM Character", {}
            ).get("CLIP similarity")

    tiles = [
        (f"{best['val_accuracy'] * 100:.1f}%", "Validation accuracy"),
        (
            f"{test_accuracy * 100:.1f}%" if test_accuracy is not None else "Not run",
            "Test accuracy"
        ),
        (f"{best_epoch} of {total_epochs}", "Saved epoch"),
        (f"{best['val_loss']:.3f}", "Validation loss"),
    ]

    if fit is not None:

        tiles.append((f"{fit:.3f}", "Caption fits picture"))

    cols = st.columns(len(tiles))

    for col, (num, label) in zip(cols, tiles):

        with col:

            st.markdown(
                f"<div class='stat'><div class='stat-num'>{num}</div>"
                f"<div class='stat-label'>{label}</div></div>",
                unsafe_allow_html=True
            )

    st.write("")

    if test_accuracy is None:

        test_note = (
            "Test accuracy has not been measured yet. Run metrics.py "
            "(evaluate_model.py) and reload this page."
        )

    elif test_cleaned:

        test_note = (
            "Test accuracy is measured on separate test images that were never "
            "used for training or for choosing the saved epoch, with the same "
            "caption cleaning as training. It is the final score."
        )

    else:

        test_note = (
            "Test accuracy was measured on raw, uncleaned test captions, so it "
            "is not directly comparable with validation accuracy. Run "
            "clean_captions.py, then metrics.py again, for a fair figure."
        )

    st.markdown(
        "<div class='panel'>"
        "<p style='color:#EDE9FF;margin:0 0 10px 0'><b>Validation accuracy</b> "
        "is measured on held-out training images and is used to pick the "
        "saved epoch.</p>"
        f"<p style='color:#EDE9FF;margin:0'>{test_note}</p>"
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    if best_epoch == total_epochs:

        status = (
            "Validation loss was still falling when training stopped, so the "
            "model was not finished learning. More epochs or more images "
            "should raise the accuracy."
        )

    else:

        status = (
            f"The best model came at epoch {best_epoch}. Later epochs were "
            "worse on unseen images, which is a sign of overfitting, so "
            "training longer on the same images will not help. More images will."
        )

    st.markdown(
        "<div class='panel'>"
        f"<p style='color:#EDE9FF;margin:0'>{status}</p>"
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    plt.rcParams.update({
        "figure.facecolor": "#221A4E",
        "axes.facecolor": "#221A4E",
        "axes.edgecolor": "#5B4FA8",
        "axes.labelcolor": "#EDE9FF",
        "text.color": "#EDE9FF",
        "xtick.color": "#A79FD6",
        "ytick.color": "#A79FD6",
        "grid.color": "#3A2F73",
        "font.size": 10,
    })

    left, right = st.columns(2)

    with left:

        st.subheader("Validation accuracy")

        fig, ax = plt.subplots(figsize=(5.2, 3.6))

        ax.plot(
            log["epoch"],
            log["val_accuracy"] * 100,
            color="#FFD166",
            linewidth=2.2,
            marker="o",
            markersize=4
        )

        ax.scatter(
            [best_epoch],
            [best["val_accuracy"] * 100],
            color="#FF3D7F",
            zorder=3,
            s=70,
            label="Saved model"
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, max(60, log["val_accuracy"].max() * 100 + 5))
        ax.grid(alpha=.3)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8, loc="lower right")

        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)

        fig.tight_layout()

        st.pyplot(fig)

    with right:

        st.subheader("Loss")

        fig2, ax2 = plt.subplots(figsize=(5.2, 3.6))

        ax2.plot(
            log["epoch"],
            log["train_loss"],
            color="#6FD3FF",
            linewidth=2.2,
            label="Train"
        )

        ax2.plot(
            log["epoch"],
            log["val_loss"],
            color="#FF3D7F",
            linewidth=2.2,
            label="Validation"
        )

        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss (lower is better)")
        ax2.grid(alpha=.3)
        ax2.set_axisbelow(True)
        ax2.legend(frameon=False, fontsize=8)

        for s in ["top", "right"]:
            ax2.spines[s].set_visible(False)

        fig2.tight_layout()

        st.pyplot(fig2)

    st.subheader("Epoch by epoch")

    table = pd.DataFrame({
        "Epoch": log["epoch"].astype(int),
        "Train loss": log["train_loss"].map(lambda v: f"{v:.4f}"),
        "Validation loss": log["val_loss"].map(lambda v: f"{v:.4f}"),
        "Validation accuracy": log["val_accuracy"].map(lambda v: f"{v * 100:.1f}%"),
    })

    st.dataframe(table, hide_index=True, use_container_width=True)

    st.write("")

    st.markdown(
        "<div class='panel'>"
        "<h3 style='margin-top:0'>Reading these numbers</h3>"
        "<p style='color:#A79FD6'>Validation accuracy is measured on pictures "
        "the model never trained on. It is the share of letters guessed right "
        "when the model is shown the true letters before each one.</p>"
        "<p style='color:#A79FD6;margin-bottom:0'>It describes how well the "
        "model predicts text, not how good a finished caption is. For that, "
        "see the BLIP vs LSTM tab.</p>"
        "</div>",
        unsafe_allow_html=True
    )


def comparison_section():

    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "comparison_results.json"
    )

    if not os.path.exists(path):

        st.info(
            "No comparison yet. Run compare_models.py from the project "
            "folder, then reload this page."
        )

        return

    with open(path) as f:
        data = json.load(f)

    models = data["models"]

    blip = models.get("BLIP (pretrained)", {})

    lstm = models.get("LSTM Character")

    reference = data.get("reference_captions", {})

    st.caption(f"Scored on {data['samples']} test images, the same ones for both models.")

    # ---- headline tiles ----

    tiles = []

    if "CLIP similarity" in blip:

        tiles.append((f"{blip['CLIP similarity']:.3f}", "BLIP: caption fits picture"))

        if lstm and "CLIP similarity" in lstm:

            tiles.append((f"{lstm['CLIP similarity']:.3f}", "LSTM: caption fits picture"))

    if "CLIP win rate" in blip:

        tiles.append((f"{blip['CLIP win rate'] * 100:.0f}%", "Images where BLIP fits better"))

    tiles.append((f"{data['samples']}", "Test images scored"))

    cols = st.columns(len(tiles))

    for col, (num, label) in zip(cols, tiles):

        with col:

            st.markdown(
                f"<div class='stat'><div class='stat-num'>{num}</div>"
                f"<div class='stat-label'>{label}</div></div>",
                unsafe_allow_html=True
            )

    st.write("")

    plt.rcParams.update({
        "figure.facecolor": "#221A4E",
        "axes.facecolor": "#221A4E",
        "axes.edgecolor": "#5B4FA8",
        "axes.labelcolor": "#EDE9FF",
        "text.color": "#EDE9FF",
        "xtick.color": "#A79FD6",
        "ytick.color": "#A79FD6",
        "grid.color": "#3A2F73",
        "font.size": 10,
    })

    colours = {
        "BLIP (pretrained)": "#FFD166",
        "LSTM Character": "#FF3D7F",
        "Real captions": "#6FD3FF",
    }

    left, right = st.columns(2)

    # ---- chart 1: how well the words match the real caption ----

    with left:

        st.subheader("Match with the real caption")

        keys = ["BLEU-4", "ROUGE-L", "METEOR", "Word F1"]

        fig, ax = plt.subplots(figsize=(5.2, 3.6))

        names = list(models.keys())

        width = 0.8 / len(names)

        x = np.arange(len(keys))

        top = 0.05

        for i, name in enumerate(names):

            vals = [models[name].get(k) or 0 for k in keys]

            top = max(top, max(vals))

            bars = ax.bar(
                x + (i - (len(names) - 1) / 2) * width,
                vals,
                width,
                label=name,
                color=colours.get(name, "#6FD3FF")
            )

            ax.bar_label(bars, fmt="%.3f", color="#EDE9FF", fontsize=7, padding=2)

        ax.set_xticks(x)
        ax.set_xticklabels(keys)
        ax.set_ylim(0, top * 1.3)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=.3)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)

        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)

        fig.tight_layout()

        st.pyplot(fig)

    # ---- chart 2: how well the caption fits the picture ----

    with right:

        st.subheader("Fit with the picture")

        if "CLIP similarity" not in blip:

            st.info("CLIP was not available when the comparison ran.")

        else:

            labels, vals, cols_ = [], [], []

            for name in models:

                labels.append(name.replace(" (pretrained)", ""))
                vals.append(models[name]["CLIP similarity"])
                cols_.append(colours.get(name, "#6FD3FF"))

            if "CLIP similarity" in reference:

                labels.append("Real captions")
                vals.append(reference["CLIP similarity"])
                cols_.append(colours["Real captions"])

            fig2, ax2 = plt.subplots(figsize=(5.2, 3.6))

            bars = ax2.bar(labels, vals, color=cols_, width=0.55)

            ax2.bar_label(bars, fmt="%.3f", color="#EDE9FF", fontsize=8, padding=2)

            ax2.set_ylim(0, max(vals) * 1.3)
            ax2.set_ylabel("CLIP similarity")
            ax2.grid(axis="y", alpha=.3)
            ax2.set_axisbelow(True)

            for s in ["top", "right"]:
                ax2.spines[s].set_visible(False)

            fig2.tight_layout()

            st.pyplot(fig2)

    # ---- full table ----

    st.write("")
    st.subheader("All scores")

    def fmt(v):

        if v is None:
            return "n/a"

        return f"{v:.4f}" if isinstance(v, float) else str(v)

    table = {"Metric": list(blip.keys())}

    for name, vals in models.items():

        table[name] = [fmt(vals.get(k)) for k in blip.keys()]

    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)

    # ---- next-token accuracy, each model on its own tokens ----

    token = data.get("token_level", {})

    if token:

        st.write("")
        st.subheader("Next-token accuracy")

        st.dataframe(
            pd.DataFrame([
                {
                    "Model": name,
                    "Token type": v["Token type"],
                    "Accuracy": f"{v['Next-token accuracy'] * 100:.1f}%",
                    "Perplexity": f"{v['Perplexity']:.2f}",
                }
                for name, v in token.items()
            ]),
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Each model is scored on its own tokens, so these two rows should "
            "not be set against each other. BLIP predicts word pieces and the "
            "LSTM predicts single characters."
        )

    # ---- examples ----

    samples_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "comparison_samples.csv"
    )

    if os.path.exists(samples_path):

        st.write("")
        st.subheader("Examples")

        samples = pd.read_csv(samples_path).head(8)

        keep = {"reference": "Real caption", "blip": "BLIP", "lstm": "LSTM"}

        samples = samples[[c for c in keep if c in samples.columns]].rename(columns=keep)

        st.dataframe(samples, hide_index=True, use_container_width=True)

    st.write("")

    st.markdown(
        "<div class='panel'>"
        "<h3 style='margin-top:0'>Reading this comparison</h3>"
        "<p style='color:#A79FD6'>The real captions are the meme text printed on "
        "each image. BLIP was built to describe what a picture shows, not to copy "
        "text written on it, so its word-overlap scores can stay low even when "
        "its caption is accurate.</p>"
        "<p style='color:#A79FD6;margin-bottom:0'>The fit-with-picture score "
        "avoids that problem. It measures how well each caption matches the "
        "image itself, so it is the fairer way to compare the two.</p>"
        "</div>",
        unsafe_allow_html=True
    )


def evaluation_page():

    masthead("How the models score on the test set.")

    training_tab, compare_tab, test_tab = st.tabs(
        ["LSTM training", "BLIP vs LSTM", "LSTM test scores"]
    )

    with training_tab:

        training_section()

    with compare_tab:

        comparison_section()

    with test_tab:

        lstm_results_section()


# =====================================
# ABOUT
# =====================================

def about_page():

    masthead(
        "Edgy Humor is a final-year project on image-conditioned "
        "text generation, using memes as the training domain."
    )

    left, right = st.columns(2)

    with left:

        st.markdown(
            "<div class='panel'><dl class='spec'>"
            "<dt>Dataset</dt><dd>6,992 labelled meme images, "
            "split into train and test sets.</dd>"
            "<dt>Encoder</dt><dd>ResNet50 pretrained on ImageNet, "
            "backbone frozen, with a trained 2048 to 512 projection.</dd>"
            "<dt>Models</dt><dd>BLIP (pretrained, used for the captions) and "
            "a character-level LSTM trained on the meme dataset.</dd>"
            "<dt>Metrics</dt><dd>BLEU and ROUGE against reference captions.</dd>"
            "</dl></div>",
            unsafe_allow_html=True
        )

    with right:

        st.markdown(
            "<div class='panel'><dl class='spec'>"
            "<dt>Built with</dt><dd>Python, PyTorch, Hugging Face "
            "Transformers, Streamlit, pandas, NumPy, Matplotlib.</dd>"
            "<dt>Training</dt><dd>Adam optimiser, cross-entropy loss with "
            "padding ignored, greedy decoding at inference.</dd>"
            "<dt>Running it</dt><dd>Models load from saved_models/ and are "
            "cached, so the first caption takes longest.</dd>"
            "</dl></div>",
            unsafe_allow_html=True
        )


# =====================================
# ROUTING
# =====================================

if page == "Home":
    home_page()

elif page == "Sign in":
    login_page()

elif page == "Make a meme":
    meme_generator_page()

elif page == "Model results":
    evaluation_page()

elif page == "About":
    about_page() 