import numpy as np
import pandas as pd

from scripts.study_ema_breakouts import observation_frame, range_compression


def test_breakout_outcome_uses_later_closes_and_features_ignore_them():
    market = pd.Series(np.full(140, 100.0))
    anchors = np.arange(len(market)) == 119
    start = observation_frame(market, anchors, 5).loc[119]
    later = market.copy()
    later.iloc[120] = 102
    hit = observation_frame(later, anchors, 5).loc[119]
    assert not start.hit and hit.hit
    assert (start.bucket, start["5"], start["10"]) == (hit.bucket, hit["5"], hit["10"])
    later.iloc[124] = np.nan
    unresolved = observation_frame(later, anchors, 5).loc[119]
    assert not unresolved.observed


def test_compression_uses_closes_through_the_observation_only():
    wide_then_narrow = pd.Series([80.0, 120.0] * 7 + [80.0, 98.0, 101.0, 100.0, 99.0, 100.0, 120.0])
    assert bool(range_compression(wide_then_narrow).iloc[19])
    assert not range_compression(wide_then_narrow).iloc[20]
    assert not range_compression(pd.Series([100.0] * 25)).any()
