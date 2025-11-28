import torch
from torch import nn


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM classifier on top of HuBERT embeddings."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, input_dim)
        lstm_out, (hidden, _) = self.lstm(x)
        # hidden shape: (num_layers * num_directions, batch, hidden_dim)
        # For bidirectional, reshape to (num_layers, num_directions, batch, hidden_dim)
        batch_size = x.size(0)
        hidden = hidden.view(self.num_layers, 2, batch_size, self.hidden_dim)
        # Concatenate forward and backward from the last layer
        forward_last = hidden[-1, 0, :, :]
        backward_last = hidden[-1, 1, :, :]
        features = torch.cat([forward_last, backward_last], dim=1)
        logits = self.classifier(self.dropout(features))
        return logits
