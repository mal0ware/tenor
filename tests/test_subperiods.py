"""The 2026-12-16 subperiod table: the three periods tile the long sample."""

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from tenor import subperiods, synthetic


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return subperiods.subperiod_table(synthetic.simulate_zero_panel(n_days=10800))


def test_periods_are_contiguous_and_do_not_overlap() -> None:
    bounds = [(pd.Period(lo, "M"), pd.Period(hi, "M")) for _, lo, hi in subperiods.PERIODS]
    for (_, hi), (lo, _) in pairwise(bounds):
        assert lo == hi + 1


def test_subperiods_tile_the_full_sample(table: pd.DataFrame) -> None:
    labels = [label for label, _, _ in subperiods.PERIODS]
    present = [s for s in labels if s in set(table["sample"])]
    assert present == labels
    key = ["horizon_months", "model", "maturity_months"]
    full = table[table["sample"] == "full"].set_index(key)
    parts = table[table["sample"].isin(present)].groupby(key)
    # Forecast counts add up, and so do squared errors: the periods partition the targets.
    counts = parts["forecasts"].sum()
    assert (counts.sort_index() == full["forecasts"].sort_index()).all()
    shares = parts["mse_share"].sum()
    np.testing.assert_allclose(shares.to_numpy(), 1.0, atol=1e-9)
    assert np.allclose(full["mse_share"], 1.0)


def test_ratio_grid_has_one_row_per_sample_and_horizon(table: pd.DataFrame) -> None:
    grid = subperiods.ratio_grid(table)
    assert grid.index.is_unique
    assert set(grid.index.get_level_values("sample")) == set(table["sample"])
    assert (grid.drop(columns="forecasts") > 0).all().all()
