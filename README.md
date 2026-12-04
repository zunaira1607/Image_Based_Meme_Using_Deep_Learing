# Image_Based_Meme_Using_Deep_Learing
Generating Memes based on the input image
# Edgy Humor: Image-Based Meme Caption Generator

Upload a picture and get a caption back. The project trains a ResNet50 + LSTM
captioning model on labelled meme images, compares it with the pretrained BLIP
model, and shows both in a Streamlit website.

## Models

- **BLIP (pretrained):** describes what a picture shows in a proper sentence.
- **LSTM Character (trained here):** a frozen ResNet50 encoder plus a
  character-level LSTM decoder that writes the caption one letter at a time.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Change the `BASE` dataset path in the scripts to the `Dataset` folder on your machine.

## Run

Run from the project root, in this order.

```powershell
python add_eos_token.py                  # once only: adds the end-of-caption token
python clean_captions.py                 # writes train_clean.csv and test_clean.csv
python training\lstm_char.py 2000 20    # images, max epochs (saves the best epoch)
python evaluation\metrics.py 200         # scores 200 test images
python compare_models.py 50              # optional: BLIP vs LSTM (needs transformers)
streamlit run app.py                     # starts the website
```


Accuracy is the share of letters predicted correctly given the true previous
letters. It shows how well the model predicts text, not how good a finished
caption is.

## Limitations

- The LSTM is trained from scratch on a small dataset, so it learns spelling
  better than it learns what the picture shows.
- Dataset captions are noisy (watermarks, usernames), which caps the scores.
- BLIP describes pictures accurately but is not trained to be funny.

## Notes

Model weights are not included because of file size. Train them with the steps
above. The login in `app.py` is a demo and is not secure.

##screenshots
<img width="1908" height="894" alt="ed6" src="https://github.com/user-attachments/assets/82917a43-f07a-404c-b07d-5d39e30a2b27" />
<img width="1908" height="894" alt="ed5" src="https://github.com/user-attachments/assets/94bcad32-069e-4759-8237-5d43a053315e" />
<img width="1908" height="894" alt="ed4" src="https://github.com/user-attachments/assets/c5f28206-ead7-4ff4-aeca-bc5686aa6ee6" />
<img width="1908" height="894" alt="ed3" src="https://github.com/user-attachments/assets/c2b37858-a568-42fb-858c-8cce0c5647db" />
<img width="1908" height="894" alt="ed2" src="https://github.com/user-attachments/assets/7ea3d39f-3980-4040-9d84-0db6f47d932f" />
<img width="1908" height="894" alt="ed1" src="https://github.com/user-attachments/assets/2cf18da6-708e-4cb4-9ff7-a4fe8cb64dc7" />

