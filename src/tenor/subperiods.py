"""RMSE ratios by subperiod, added 2026-12-16 as a robustness check.

The published tables split the long sample into four periods chosen after the
par-yield results were seen. This module splits it a second way, into three
periods that follow the policy regimes: before the 2008 crisis, the
zero-bound years, and the years since the first hike of December 2015:

    1994-2007   1994-01 to 2007-12
    2008-2015   2008-01 to 2015-12
    2016-2026   2016-01 to 2026-12

Periods are by target month, as in the published tables. The three tile the
long sample: every forecast falls in exactly one of them.
"""

from __future__ import annotations

import pandas as pd

from tenor import data as D
from tenor import pipeline

PERIODS: tuple[tuple[str, str, str], ...] = (
    ("1994-2007", "1994-01", "2007-12"),
    ("2008-2015", "2008-01", "2015-12"),
    ("2016-2026", "2016-01", "2026-12"),
)


def subperiod_table(
    zero: pd.DataFrame,
    cfg: pipeline.Config | None = None,
    periods: tuple[tuple[str, str, str], ...] = PERIODS,
) -> pd.DataFrame:
    """Forecast scores against the random walk for the full sample and each period.

    ``zero`` is the daily zero-coupon panel that :func:`tenor.pipeline.run` takes.
    Returns the ``versus`` rows (every model, horizon and maturity) for the
    samples "full" and each label in ``periods``, plus a column ``mse_share``:
    the period's share of the full-sample squared error of the model.
    """
    cfg = cfg or pipeline.Config()
    monthly = D.month_end(zero.loc[f"{cfg.zero_start}-01" :])
    tau = [float(c) for c in monthly.columns]
    first = pipeline._month_index(monthly, cfg.zero_first_target, "left")
    if first is None:
        raise ValueError("the zero-coupon panel ends before the first forecast target")
    rows, _ = pipeline.forecast_tables("zero", monthly, tau, first, periods, cfg)
    versus = pd.DataFrame(rows.versus)
    keep = {"full", *(label for label, _, _ in periods)}
    versus = versus[versus["sample"].isin(keep)].reset_index(drop=True)
    sse = versus["rmse"] ** 2 * versus["forecasts"]
    key = ["horizon_months", "model", "maturity_months"]
    full_sse = (
        versus.assign(sse=sse)[versus["sample"] == "full"].set_index(key)["sse"].rename("full_sse")
    )
    versus = versus.join(full_sse, on=key)
    versus["mse_share"] = sse / versus["full_sse"]
    return versus.drop(columns="full_sse")


def ratio_grid(table: pd.DataFrame, model: str = "ns_ar") -> pd.DataFrame:
    """RMSE ratio of ``model`` to the random walk, one row per sample and horizon."""
    sub = table[table["model"] == model]
    grid = sub.pivot_table(
        index=["sample", "horizon_months"], columns="maturity_months", values="rmse_ratio"
    )
    counts = sub.groupby(["sample", "horizon_months"])["forecasts"].first()
    return grid.assign(forecasts=counts)
