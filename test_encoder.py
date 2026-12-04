from models.encoder import EncoderCNN
import torch

model = EncoderCNN(embed_size=512)

dummy = torch.randn(4, 3, 224, 224)

output = model(dummy)

print(output.shape)