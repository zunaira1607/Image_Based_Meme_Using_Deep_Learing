from models.lstm_decoder import DecoderLSTM
import torch

batch_size = 4
embed_size = 512
hidden_size = 512
vocab_size = 1000

decoder = DecoderLSTM(
    embed_size=embed_size,
    hidden_size=hidden_size,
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

outputs = decoder(
    features,
    captions
)

print(outputs.shape)