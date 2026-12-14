"""Footstep classifiers: 1D-CNN, LSTM, Transformer (comparable size, ~50-110k parameters)."""
import torch
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, c_in, n_static, hidden=64):
        super().__init__()

        def block(ci, co, k):
            return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2), nn.BatchNorm1d(co), nn.ReLU())
        self.net = nn.Sequential(block(c_in, hidden, 7), block(hidden, hidden, 5), nn.MaxPool1d(2),
                                 block(hidden, 2 * hidden, 5), nn.MaxPool1d(2), block(2 * hidden, 2 * hidden, 3))
        self.head = nn.Sequential(nn.Linear(2 * hidden + n_static, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, s):           # x: (B, T, C)
        h = self.net(x.transpose(1, 2)).mean(-1)
        return self.head(torch.cat([h, s], 1)).squeeze(1)


class LSTMClf(nn.Module):
    def __init__(self, c_in, n_static, hidden=64):
        super().__init__()
        self.inp = nn.Linear(c_in, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(2 * hidden + n_static, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, s):
        h, (hn, _) = self.lstm(torch.relu(self.inp(x)))
        z = torch.cat([hn[-1], h.mean(1), s], 1)
        return self.head(z).squeeze(1)


class TransformerClf(nn.Module):
    def __init__(self, c_in, n_static, d=64, layers=3, heads=4, patch=4, T=100):
        super().__init__()
        self.patch = patch
        self.embed = nn.Linear(c_in * patch, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, T // patch + 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d + n_static, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, s):
        B, T, C = x.shape
        x = x.reshape(B, T // self.patch, self.patch * C)
        h = torch.cat([self.cls.expand(B, -1, -1), self.embed(x)], 1) + self.pos
        h = self.norm(self.enc(h))[:, 0]
        return self.head(torch.cat([h, s], 1)).squeeze(1)


MODELS = {"cnn": CNN1D, "lstm": LSTMClf, "transformer": TransformerClf}
