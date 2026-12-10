"""Step 7 - design matrix for the end-term model (predict log sale price).

Rows: market deals (> $10,000), one per deal, multi-lot deals excluded (their price is a
total over several lots, not this lot's). Split ONCE, before anything else, by time:
train = sales in 2016-2023, test = 2024-2025 (the data is time-ordered, so we train on the
past and predict the future). Every later run uses this same split.

Everything learned from data (medians for missing values, means/SDs for scaling, the list of
category levels) comes from the TRAINING rows only and is applied unchanged to the test rows.

Features (one sparse row per deal):
  * intercept
  * numeric, standardised: log1p floor area, log1p land area, log1p residential / commercial /
    total units, year built, sale year, latitude, longitude
  * missing-value indicators for floor area, land area, units, year built, coordinates
    (for prediction we impute the train median and let the indicator carry "not recorded";
    the inference tests in Section 5 never imputed)
  * one-hot: neighbourhood, building category, building class at sale, tax class, sale month
Writes data/processed/ml_design.npz (+ _meta) and reports/ml_design.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from common import CLEAN_PKL, REPORTS  # noqa: E402
from ml_common import ML_META, ML_NPZ, TRAIN_LAST_YEAR  # noqa: E402

NUMERIC = {  # name -> (source column, transform)
    "log_floor_area": ("gross_sqft", np.log1p),
    "log_land_area": ("land_sqft", np.log1p),
    "log_res_units": ("residential_units", np.log1p),
    "log_com_units": ("commercial_units", np.log1p),
    "log_total_units": ("total_units", np.log1p),
    "year_built": ("year_built", None),
    "sale_year": ("sale_year", None),
    "latitude": ("latitude", None),
    "longitude": ("longitude", None),
}
MISSING_FLAGS = {"floor_area_missing": "gross_sqft", "land_area_missing": "land_sqft",
                 "units_missing": "total_units", "year_built_missing": "year_built",
                 "coords_missing": "latitude"}
ONE_HOT = ["neighborhood", "building_category", "building_class_at_sale", "tax_class_at_sale", "sale_month"]


def main():
    df = pd.read_pickle(CLEAN_PKL)
    d = df[df["is_market"] & ~df["multi_lot_sale"]].copy()
    d["y"] = np.log(d["sale_price"].astype(float))
    is_tr = (d["sale_year"] <= TRAIN_LAST_YEAR).to_numpy()
    tr, te = d[is_tr], d[~is_tr]

    blocks, names = [], ["intercept"]
    ones = np.ones((len(d), 1))
    blocks.append(sp.csr_matrix(ones))
    num = pd.DataFrame(index=d.index)
    for name, (col, f) in NUMERIC.items():
        v = d[col].astype(float)
        if f is not None:
            v = f(v)
        med = v[is_tr].median()                      # train median
        num[name] = v.fillna(med)
    mu, sd = num[is_tr].mean(), num[is_tr].std()      # train mean / SD
    num = (num - mu) / sd
    blocks.append(sp.csr_matrix(num.to_numpy()))
    names += list(NUMERIC)
    flags = np.column_stack([d[c].isna().to_numpy(float) for c in MISSING_FLAGS.values()])
    blocks.append(sp.csr_matrix(flags))
    names += list(MISSING_FLAGS)
    for col in ONE_HOT:
        levels = sorted(tr[col].dropna().astype(str).unique())   # train levels only
        pos = {lv: i for i, lv in enumerate(levels)}
        codes = d[col].astype(str).map(pos)
        ok = codes.notna().to_numpy()
        rows = np.nonzero(ok)[0]
        blocks.append(sp.csr_matrix((np.ones(len(rows)), (rows, codes[ok].astype(int).to_numpy())),
                                    shape=(len(d), len(levels))))
        names += [f"{col}={lv}" for lv in levels]
    X = sp.hstack(blocks, format="csr")
    Xtr, Xte = X[is_tr], X[~is_tr]
    ytr, yte = d["y"].to_numpy()[is_tr], d["y"].to_numpy()[~is_tr]
    np.savez_compressed(ML_NPZ, tr_data=Xtr.data, tr_indices=Xtr.indices, tr_indptr=Xtr.indptr,
                        tr_shape=np.array(Xtr.shape), te_data=Xte.data, te_indices=Xte.indices,
                        te_indptr=Xte.indptr, te_shape=np.array(Xte.shape), ytr=ytr, yte=yte,
                        year_tr=d["sale_year"].to_numpy(int)[is_tr])
    np.savez(ML_META, names=np.array(names, dtype=object))

    n, k = X.shape
    lines = ["# End-term design matrix", "",
             f"* Rows: {n:,} market deals (multi-lot deals excluded); response = log(sale price).",
             f"* Split (time-ordered, fixed): train = sales 2016-{TRAIN_LAST_YEAR}: {len(ytr):,} rows; "
             f"test = 2024-2025: {len(yte):,} rows ({100 * len(yte) / n:.1f}%).",
             f"* Columns after encoding: {k} = 1 intercept + {len(NUMERIC)} numeric + {len(MISSING_FLAGS)} "
             f"missing flags + " + " + ".join(f"{sum(nm.startswith(c + '=') for nm in names)} {c}"
                                               for c in ONE_HOT) + " one-hot.",
             f"* Size after encoding: {n:,} x {k} = {n * k:,} cells (train {len(ytr):,} x {k} = {len(ytr) * k:,}).",
             f"* Non-zeros in the training matrix: {Xtr.nnz:,} ({100 * Xtr.nnz / (Xtr.shape[0] * k):.1f}% dense).",
             "* Medians, means, SDs and category levels are learned on the training rows only."]
    (REPORTS / "ml_design.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
