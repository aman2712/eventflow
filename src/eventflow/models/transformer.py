"""Causal Transformer sequence model: attends over a machine's whole history at every step.

Where the GRU (models/gru.py) carries one running summary of the past, the Transformer lets
every position look back at each earlier event directly and learn which ones matter (e.g. the
last RECOVERY 40 steps ago). Same inputs as the GRU, so the comparison is about architecture:

  input      event embedding + projected sequence channels (sequences.py, which include the
             position) + static embeddings, projected to d_model
  encoder    `layers` pre-norm Transformer blocks (`heads` attention heads, feed-forward width
             `ff`) under a causal mask: position p attends only to positions <= p. Sequences are
             padded at the end, so no real position ever attends to padding.
  order      ALiBi (Press et al., 2022): each head's attention score to an event k steps back is
             lowered by slope_h * k, with slopes 2^(-8h/heads) (1/4 to 1/256 for 4 heads). Every head starts out
             favouring recent events, the steep ones strongly and the shallow ones barely, and
             learns from there. The EDA found the useful memory fades with distance (EDA.md
             section 4). A learned position embedding instead let the model memorise its
             training sequences (DECISIONS.md D18).
  head       LayerNorm, dropout, linear: logits for the next event at every position

Training and scoring are shared with every sequence model (models/sequence_training.py).
Runner adapter: transformer_fit_predict(fold, **params), registered as "transformer".
"""
from functools import partial

from .sequence_training import fit_predict_sequences, split_params

ARCHITECTURE = dict(d_model=128, heads=4, layers=3, ff=256, event_dim=32, input_dim=64, static_dim=4, dropout=0.1)


def alibi_mask(T, heads, device=None):
    """(heads, T, T) additive attention mask: -slope_h * distance to earlier events, -inf to later ones."""
    import torch
    slopes = 2.0 ** (-8.0 * torch.arange(1, heads + 1, device=device) / heads)
    pos = torch.arange(T, device=device)
    distance = (pos[:, None] - pos[None, :]).float()
    return torch.where(distance >= 0, -slopes[:, None, None] * distance, float("-inf"))


def build_transformer(n_classes, n_channels, static_sizes, d_model, heads, layers, ff, event_dim, input_dim,
                      static_dim, dropout):
    import torch
    nn, F = torch.nn, torch.nn.functional

    class Block(nn.Module):
        """Pre-norm Transformer block: attention under the ALiBi mask, then a feed-forward layer.

        Written out rather than taken from nn.TransformerEncoderLayer, whose inference fast path
        mishandles a per-head mask such as ALiBi's (tests/test_transformer.py)."""

        def __init__(self):
            super().__init__()
            self.norm_attention, self.norm_ff = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
            self.qkv, self.out = nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d_model))
            self.drop = nn.Dropout(dropout)

        def forward(self, x, mask):
            B, T, _ = x.shape
            q, k, v = self.qkv(self.norm_attention(x)).view(B, T, 3, heads, -1).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout if self.training else 0.0)
            x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, d_model)))
            return x + self.drop(self.ff(self.norm_ff(x)))

    class CausalTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.event = nn.Embedding(n_classes + 1, event_dim, padding_idx=0)
            self.static = nn.ModuleList([nn.Embedding(s + 1, static_dim) for s in static_sizes])
            self.inputs = nn.Sequential(nn.Linear(n_channels, input_dim), nn.GELU())
            self.project = nn.Linear(event_dim + input_dim + static_dim * len(static_sizes), d_model)
            self.blocks = nn.ModuleList([Block() for _ in range(layers)])
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes))

        def forward(self, events, inputs, static):
            T = events.shape[1]
            st = [emb(static[:, j]).unsqueeze(1).expand(-1, T, -1) for j, emb in enumerate(self.static)]
            x = self.project(torch.cat([self.event(events), self.inputs(inputs), *st], dim=-1))
            mask = alibi_mask(T, heads, events.device)                     # (heads, T, T), shared by the batch
            for block in self.blocks:
                x = block(x, mask)
            return self.head(x)

    if d_model % heads:
        raise ValueError(f"d_model={d_model} must be divisible by heads={heads}")
    return CausalTransformer()


def transformer_fit_predict(fold, **params):
    """Runner adapter (see evaluate.py). params: ARCHITECTURE and sequence_training.TRAINING_DEFAULTS keys."""
    architecture, training = split_params(params, ARCHITECTURE)
    return fit_predict_sequences(fold, partial(build_transformer, **architecture), training, "transformer")
