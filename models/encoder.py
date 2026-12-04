import torch
import torch.nn as nn
import torchvision.models as models


class EncoderCNN(nn.Module):

    def __init__(
        self,
        embed_size=512,
        fine_tune=False
    ):

        super().__init__()

        self.fine_tune = fine_tune

        # Load pretrained ResNet50
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )

        # Remove classification layer
        modules = list(resnet.children())[:-1]

        self.resnet = nn.Sequential(*modules)

        # Freeze parameters by default
        for param in self.resnet.parameters():
            param.requires_grad = fine_tune

        # Projection layer
        self.embed = nn.Linear(
            2048,
            embed_size
        )

        # Batch normalization
        self.bn = nn.BatchNorm1d(
            embed_size,
            momentum=0.01
        )

        self.dropout = nn.Dropout(
            p=0.3
        )

    def train(self, mode=True):

        super().train(mode)

        # The ResNet backbone is frozen, so keep its BatchNorm layers in
        # eval mode. Otherwise they use noisy batch statistics (batch size 8)
        # and drift their running averages during training, so the features
        # seen while training differ from the ones seen in the app.
        if not self.fine_tune:

            self.resnet.eval()

        return self

    def project(self, pooled):

        # Everything after the frozen ResNet: projection, batch norm, dropout.
        # Training uses this directly on pre-computed ResNet outputs.
        features = self.embed(pooled)

        features = self.bn(features)

        features = self.dropout(features)

        return features

    def forward(self, images):

        with torch.no_grad():

            features = self.resnet(images)

        features = features.reshape(
            features.size(0),
            -1
        )

        return self.project(features)