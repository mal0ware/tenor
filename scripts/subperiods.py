"""RMSE ratio of the Nelson-Siegel AR(1) to the random walk by subperiod.

Usage:
    uv run python scripts/subperiods.py                       # real data in data/
    uv run python scripts/subperiods.py --synthetic --out DIR # simulated panel

Reads only ``data/feds200628.csv``, already downloaded by ``fetch_data.py``,
and checks the zero-coupon panel against the hash in
``results/data_vintage.json`` before writing. Writes
``results/robustness/subperiods.csv``, ``subperiods.md`` and
``fig_subperiods.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tenor import data as D  # noqa: E402
from tenor import gsw, subperiods, synthetic  # noqa: E402

LABELS = {3.0: "3m", 12.0: "1y", 36.0: "3y", 60.0: "5y", 120.0: "10y"}


def markdown(grid, table) -> str:  # type: ignore[no-untyped-def]
    """The table as markdown, one block per horizon."""
    lines = [
        "# Nelson-Siegel AR(1) RMSE over random-walk RMSE, by target period",
        "",
        "Written by `scripts/subperiods.py`. Above 1 means the random walk was more accurate.",
        "",
    ]
    for h in sorted(grid.index.get_level_values("horizon_months").unique()):
        lines += [
            f"## {h}-month horizon",
            "",
            "| Targets | Forecasts | "
            + " | ".join(LABELS.values())
            + " | share of squared error (5y) |",
            "|---|---|" + "---|" * (len(LABELS) + 1),
        ]
        for sample in ("full", *(label for label, _, _ in subperiods.PERIODS)):
            row = grid.loc[(sample, h)]
            share = table[
                (table["sample"] == sample)
                & (table["horizon_months"] == h)
                & (table["model"] == "ns_ar")
                & (table["maturity_months"] == 60.0)
            ]["mse_share"].iloc[0]
            cells = " | ".join(f"{row[m]:.3f}" for m in LABELS)
            lines.append(f"| {sample} | {int(row['forecasts'])} | {cells} | {share:.2f} |")
        lines.append("")
    return "\n".join(lines)


def figure(grid, path: Path) -> None:  # type: ignore[no-untyped-def]
    """12-month ratio by maturity, one line per sample."""
    fig, ax = plt.subplots(figsize=(7, 4))
    maturities = [c for c in grid.columns if c != "forecasts"]
    for sample in ("full", *(label for label, _, _ in subperiods.PERIODS)):
        row = grid.loc[(sample, 12)]
        style = "k--" if sample == "full" else "-"
        ax.plot([m / 12 for m in maturities], [row[m] for m in maturities], style, label=sample)
    ax.axhline(1.0, color="grey", lw=0.8)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("RMSE ratio to random walk, 12-month horizon")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    """Score the subperiods and write the outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "robustness")
    args = parser.parse_args()
    if args.synthetic:
        if args.out.resolve() == (ROOT / "results" / "robustness").resolve():
            parser.error("--synthetic needs --out pointing outside results/")
        zero = synthetic.simulate_zero_panel()
    else:
        curve = gsw.read_gsw_csv(args.data_dir / gsw.FILE_NAME)
        zero = gsw.zero_panel(curve, start=gsw.SAMPLE_START, end=D.SAMPLE_END)
        vintage = json.loads((ROOT / "results" / "data_vintage.json").read_text(encoding="utf-8"))
        if D.panel_sha256(zero) != vintage["zero_panel"]["panel_sha256"]:
            sys.exit("the zero-coupon panel differs from the one behind the committed results")
    table = subperiods.subperiod_table(zero)
    grid = subperiods.ratio_grid(table)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "subperiods.csv", index=False, float_format="%.4f", lineterminator="\n")
    text = markdown(grid, table)
    (args.out / "subperiods.md").write_text(text + "\n", encoding="utf-8", newline="\n")
    figure(grid, args.out / "fig_subperiods.png")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
