import torch
import torch.nn as nn
from m_config import Config
#from m_configNIST import Config

class CNNLSTM(nn.Module):
    def __init__(
        self,
        taps=Config.taps,
        channels=Config.channels,
        cnn_channels=Config.cnn_channels,
        hidden_size=Config.hidden_size,
        num_layers=Config.num_layers,
        dropout=Config.dropout,
    ):
        super().__init__()

        self.taps = taps
        self.channels = channels

        # CNN 2D (tap-time correlation)
        self.cnn2d = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(16),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
        )

        # CNN 1D (reduce taps)
        self.cnn1d = nn.Sequential(
            nn.Conv1d(32 * taps, cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.fc = nn.Linear(hidden_size, Config.N_model_pred * taps * channels)

    def forward(self, x):
        # x (B,T,N,C)
        B, T, N, C = x.shape

        # (B,T,N,C) → (B,C,T,N)
        x = x.permute(0,3,1,2)

        # CNN2D
        x = self.cnn2d(x)

        # reshape
        B, C2, T2, N2 = x.shape
        x = x.reshape(B, C2*N2, T2)

        # CNN1D
        x = self.cnn1d(x)

        # (B,C,T) → (B,T,C)
        x = x.permute(0,2,1)

        # LSTM
        out,_ = self.lstm(x)
        out = out[:,-1,:]
        out = self.fc(out)
        out = out.view(B, Config.N_model_pred, N, 2)

        return out