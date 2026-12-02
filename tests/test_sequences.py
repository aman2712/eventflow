"""Guards for the deep-model sequence arrays: causal channels, correct row mapping, clean padding, input removal."""
import numpy as np
import pytest

from eventflow.cleaning import Cleaner
from eventflow.data import EVENT, SEQ_ID
from eventflow.features.sequences import CHANNELS, INPUT_GROUPS, SequenceEncoder

from conftest import CLASSES, small

SMALL = small(40)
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


def test_without_zeroes_exactly_the_named_inputs_and_leaves_the_original_alone():
    before = DATA.inputs.copy()
    slim = DATA.without(["timing", "static"])
    timing = [CHANNELS.index(c) for c in INPUT_GROUPS["timing"]]
    others = [i for i in range(len(CHANNELS)) if i not in timing]
    assert (slim.inputs[:, :, timing] == 0).all() and (slim.static == 0).all()
    assert np.array_equal(slim.inputs[:, :, others], before[:, :, others]) and np.array_equal(slim.events, DATA.events)
    assert np.array_equal(DATA.inputs, before) and (DATA.static > 0).any()
    with pytest.raises(ValueError):
        DATA.without(["nonsense"])
