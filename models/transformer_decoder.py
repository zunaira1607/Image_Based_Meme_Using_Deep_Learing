import torch
import torch.nn as nn


class TransformerDecoder(nn.Module):

    def __init__(
        self,
        embed_size,
        vocab_size,
        num_heads=8,
        num_layers=6,
        dropout=0.1,
        max_length=500
    ):

        super().__init__()

        self.embed_size = embed_size

        self.embedding = nn.Embedding(
            vocab_size,
            embed_size
        )

        self.position_embedding = nn.Embedding(
            max_length,
            embed_size
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_size,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            embed_size,
            vocab_size
        )

    def forward(
        self,
        features,
        captions
    ):

        batch_size = captions.shape[0]
        seq_length = captions.shape[1]

        positions = torch.arange(
            0,
            seq_length,
            device=captions.device
        ).unsqueeze(0).expand(
            batch_size,
            seq_length
        )

        embeddings = (
            self.embedding(captions)
            +
            self.position_embedding(positions)
        )

        embeddings = self.dropout(
            embeddings
        )

        memory = features.unsqueeze(1)

        output = self.transformer_decoder(
            tgt=embeddings,
            memory=memory
        )

        output = self.fc(
            output
        )

        return output

    def generate(
        self,
        features,
        max_length=50
    ):

        generated = []

        current = torch.zeros(
            (1, 1),
            dtype=torch.long,
            device=features.device
        )

        for _ in range(max_length):

            output = self.forward(
                features,
                current
            )

            next_token = output[
                :, -1, :
            ].argmax(-1)

            generated.append(
                next_token.item()
            )

            current = torch.cat(
                [
                    current,
                    next_token.unsqueeze(1)
                ],
                dim=1
            )

        return generated