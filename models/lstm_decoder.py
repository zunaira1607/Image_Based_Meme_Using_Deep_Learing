import torch
import torch.nn as nn


class DecoderLSTM(nn.Module):

    def __init__(
        self,
        embed_size,
        hidden_size,
        vocab_size,
        num_layers=2,
        dropout=0.3
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_size
        )

        # LSTM input is [char_embedding ; image_features] at every step,
        # so it takes embed_size * 2 as its input size.
        self.lstm = nn.LSTM(
            input_size=embed_size * 2,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.fc = nn.Linear(
            hidden_size,
            vocab_size
        )

    def forward(
        self,
        features,
        captions
    ):
        """
        features:
            (batch_size, embed_size)

        captions:
            (batch_size, seq_len)   <- training passes captions[:, :-1]

        returns:
            (batch_size, seq_len + 1, vocab_size)
            so the outputs line up with the full target captions.
        """

        embeddings = self.embedding(
            captions
        )

        # Prepend a zero "start" embedding. The output then has one more
        # step than the input captions, which matches the training loop
        # (inputs captions[:, :-1], targets captions) and matches the
        # first step used in generate().
        start = torch.zeros(
            embeddings.size(0),
            1,
            embeddings.size(2),
            device=embeddings.device
        )

        embeddings = torch.cat(
            (start, embeddings),
            dim=1
        )

        seq_len = embeddings.size(1)

        # Repeat the image feature at every timestep so it cannot
        # fade out of the hidden state over a long caption.
        features_repeated = features.unsqueeze(1).repeat(1, seq_len, 1)

        lstm_input = torch.cat(
            (embeddings, features_repeated),
            dim=2
        )

        outputs, _ = self.lstm(
            lstm_input
        )

        outputs = self.dropout(
            outputs
        )

        outputs = self.fc(
            outputs
        )

        return outputs

    def generate(
        self,
        features,
        max_length=200,
        stop_token=None
    ):
        """
        Greedy decoding. The image feature is concatenated to the
        character embedding at every step (matching forward()).

        Stops when the model predicts stop_token (the index of <EOS>
        in char_vocab). With stop_token=None it runs for max_length steps.
        """

        generated = []

        states = None

        embed_size = features.size(1)

        # First step: zero "start" embedding + image feature,
        # exactly like step 0 in forward().
        start = torch.zeros(
            features.size(0),
            1,
            embed_size,
            device=features.device
        )

        inputs = torch.cat(
            (start, features.unsqueeze(1)),
            dim=2
        )

        for _ in range(max_length):

            hiddens, states = self.lstm(
                inputs,
                states
            )

            outputs = self.fc(
                hiddens.squeeze(1)
            )

            predicted = outputs.argmax(1)

            token = predicted.item()

            if stop_token is not None and token == stop_token:
                break

            generated.append(token)

            char_embed = self.embedding(
                predicted
            ).unsqueeze(1)

            inputs = torch.cat(
                (char_embed, features.unsqueeze(1)),
                dim=2
            )

        return generated