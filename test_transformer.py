from models.transformer_decoder import TransformerDecoder

import torch

batch_size = 4
embed_size = 512
vocab_size = 1000

model = TransformerDecoder(
    embed_size=embed_size,
    vocab_size=vocab_size
)

features = torch.randn(
    batch_size,
    embed_size
)

captions = torch.randint(
    0,
    vocab_size,
    (batch_size, 20)
)

output = model(
    features,
    captions
)

print(output.shape)