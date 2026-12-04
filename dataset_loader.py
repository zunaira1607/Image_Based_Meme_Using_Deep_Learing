import os
import torch
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset


class MemeDataset(Dataset):

    def __init__(
        self,
        csv_file,
        image_dir,
        vocab,
        max_length,
        tokenizer_type="char",
        transform=None
    ):

        self.df = pd.read_csv(csv_file)

        self.image_dir = image_dir

        self.vocab = vocab

        self.max_length = max_length

        self.tokenizer_type = tokenizer_type

        self.transform = transform

    def __len__(self):

        return len(self.df)

    def encode_char(self, text):

        tokens = []

        for char in text:

            tokens.append(
                self.vocab.get(
                    char,
                    self.vocab["<UNK>"]
                )
            )

        return tokens

    def encode_word(self, text):

        tokens = []

        for word in text.split():

            tokens.append(
                self.vocab.get(
                    word,
                    self.vocab["<UNK>"]
                )
            )

        return tokens

    def pad_sequence(self, tokens):

        if len(tokens) > self.max_length:

            tokens = tokens[:self.max_length]

        while len(tokens) < self.max_length:

            tokens.append(
                self.vocab["<PAD>"]
            )

        return tokens

    def __getitem__(self, idx):

        image_name = self.df.iloc[idx]["image"]

        caption = self.df.iloc[idx]["caption"]

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:

            image = self.transform(image)

        if self.tokenizer_type == "char":

            tokens = self.encode_char(
                caption
            )

            # Mark the end of the caption so the model can learn to stop.
            # (Padding cannot do this job: the loss ignores <PAD> targets.)
            if "<EOS>" in self.vocab:

                tokens = tokens[:self.max_length - 1]

                tokens.append(
                    self.vocab["<EOS>"]
                )

        else:

            tokens = self.encode_word(
                caption
            )

        tokens = self.pad_sequence(
            tokens
        )

        tokens = torch.tensor(
            tokens,
            dtype=torch.long
        )

        return image, tokens