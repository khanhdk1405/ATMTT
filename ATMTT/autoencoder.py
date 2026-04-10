import torch
import torch.nn as nn


class AutoEncoder(nn.Module):

    def __init__(self, input_dim):

        super(AutoEncoder, self).__init__()

        # =============================
        # Encoder
        # =============================

        self.encoder = nn.Sequential(

            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 8)
        )


        # =============================
        # Decoder
        # =============================

        self.decoder = nn.Sequential(

            nn.Linear(8, 16),
            nn.ReLU(),

            nn.Linear(16, 32),
            nn.ReLU(),

            nn.Linear(32, 64),
            nn.ReLU(),

            nn.Linear(64, input_dim)
        )


    # =============================
    # Forward pass
    # =============================

    def forward(self, x):

        latent = self.encoder(x)

        reconstructed = self.decoder(latent)

        return reconstructed