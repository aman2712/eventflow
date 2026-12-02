"""GRU sequence model: reads a machine's whole history and predicts the next event at every step.

Inputs per position are the event embedding, the projected sequence channels
(features/sequences.py) and the two static codes' embeddings. A unidirectional GRU's output at
position p depends only on positions <= p, so a validation prefix never sees its future.
Training and scoring are shared with every sequence model (models/sequence_training.py).
"""
from .sequence_training import sequence_model

ARCHITECTURE = dict(hidden=128, layers=2, event_dim=32, input_dim=64, static_dim=4, dropout=0.2)


def build_gru(n_classes, n_channels, static_sizes, hidden, layers, event_dim, input_dim, static_dim, dropout):
    import torch
    nn = torch.nn

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.event = nn.Embedding(n_classes + 1, event_dim, padding_idx=0)
            self.static = nn.ModuleList([nn.Embedding(s + 1, static_dim) for s in static_sizes])
            self.inputs = nn.Sequential(nn.Linear(n_channels, input_dim), nn.GELU())
            width = event_dim + input_dim + static_dim * len(static_sizes)
            self.gru = nn.GRU(width, hidden, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

        def forward(self, events, inputs, static):
            return self.forward_with_state(events, inputs, static)[0]

        def forward_with_state(self, events, inputs, static, state=None):
            """(logits for the NEXT event at every position, GRU state after the last position).

            Passing the returned state back in continues the sequence where it stopped, so a
            generator can feed one new event at a time.
            """
            T = events.shape[1]
            st = [emb(static[:, j]).unsqueeze(1).expand(-1, T, -1) for j, emb in enumerate(self.static)]
            x = torch.cat([self.event(events), self.inputs(inputs), *st], dim=-1)
            out, state = self.gru(x, state)
            return self.head(out), state                # logits: (batch, T, n_classes)

    return GRUNet()


gru_fit_predict = sequence_model(build_gru, ARCHITECTURE, "gru")
