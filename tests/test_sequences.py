"""Guards for the deep-model sequence arrays: causal channels, correct row mapping, clean padding.

Run from the repo root with:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.cleaning import Cleaner  # noqa: E402
from eventflow.data import EVENT, SEQ_ID, load_train  # noqa: E402
from eventflow.features import event_vocabulary  # noqa: E402
from eventflow.sequences import CHANNELS, SequenceEncoder  # noqa: E402

_train = load_train()
CLASSES = event_vocabulary(_train)
SMALL = _train[_train[SEQ_ID].isin(_train[SEQ_ID].drop_duplicates().iloc[:40])].reset_index(drop=True)
CLEANER = Cleaner().fit(SMALL)
CLEAN = CLEANER.transform(SMALL)
ENCODER = SequenceEncoder(CLASSES).fit(CLEAN)
DATA = ENCODER.transform(CLEAN)


def test_channels_are_causal():
    """Positions before a cut must not change when everything after the cut is deleted."""
    raw = SMALL[SMALL[SEQ_ID] == SMALL[SEQ_ID].iloc[0]]
    full = ENCODER.transform(CLEANER.transform(raw))
    for cut in (20, 97, len(raw) - 30):
        prefix = ENCODER.transform(CLEANER.transform(raw.iloc[:cut]))
        assert np.array_equal(full.events[0, :cut], prefix.events[0, :cut])
        assert np.allclose(full.inputs[0, :cut], prefix.inputs[0, :cut])


def test_locate_maps_rows_to_their_events():
    rows = np.arange(len(CLEAN))
    seq, pos = DATA.locate(rows)
    codes = CLEAN[EVENT].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    assert (DATA.events[seq, pos] == codes + 1).all()


def test_padding_is_zero_and_inputs_are_bounded():
    L = DATA.events.shape[1]
    padding = np.arange(L)[None, :] >= DATA.length[:, None]
    assert (DATA.events[padding] == 0).all() and (DATA.inputs[padding] == 0).all()
    assert (DATA.events[~padding] > 0).all()
    assert DATA.inputs.shape[2] == len(CHANNELS) and np.isfinite(DATA.inputs).all()
