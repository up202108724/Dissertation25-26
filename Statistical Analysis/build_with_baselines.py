"""
Build spearman_inference_fix_with_baselines.csv: the GNN results of
spearman_inference_fix.csv plus the Seasonal-Naive, DLinear and PatchTST
baselines (Baselines/*/), in the same schema.

The baseline CSVs are written by Baselines/experiment_config.gnn_row, so they
already share the column order, products, seeds, and the r2_score column
convention (it holds 0.5*RMSE + 0.25*MAE + 0.25*|bias|).  Only `metric`
(the graph-similarity metric, blank for graph-free models) is filled with the
graph type so every row of the file carries it, like lstm_baseline does.

Run:  python "Statistical Analysis/build_with_baselines.py"
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(HERE, "spearman_inference_fix.csv")
OUT = os.path.join(HERE, "spearman_inference_fix_with_baselines.csv")
GRAPH_TYPE = "spearman"

BASELINES = {
    "seasonal_naive": os.path.join(REPO, "Baselines", "Seasonal-Naive", "seasonal_naive_results.csv"),
    "dlinear_recursive_exog": os.path.join(REPO, "Baselines", "DLinear", "dlinear_recursive_exog_results.csv"),
    "patchtst_recursive_exog": os.path.join(REPO, "Baselines", "PatchTST", "patchtst_recursive_exog_results.csv"),
}
KEY = ["product_id", "store_id", "seed"]


def main():
    gnn = pd.read_csv(SRC)
    ref_keys = gnn[KEY].drop_duplicates()
    parts = [gnn]
    for variant, path in BASELINES.items():
        b = pd.read_csv(path)
        if list(b.columns) != list(gnn.columns):
            raise ValueError(f"{path}: columns differ from {SRC}")
        if set(b.model_variant) != {variant}:
            raise ValueError(f"{path}: expected only {variant!r}, got {sorted(set(b.model_variant))}")
        if b.duplicated(KEY).any():
            raise ValueError(f"{path}: duplicate (product, store, seed) rows")
        # every (product, store, seed) of the GNN file must be present, and nothing else
        merged = ref_keys.merge(b[KEY], how="outer", indicator=True)
        if (merged["_merge"] != "both").any():
            raise ValueError(f"{path}: (product, store, seed) set differs from {SRC}:\n"
                             f"{merged[merged._merge != 'both'].head()}")
        b = b.copy()
        b["metric"] = GRAPH_TYPE
        parts.append(b)
        print(f"+ {variant}: {len(b)} rows")

    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT, index=False)
    print(f"Wrote {OUT}: {len(out)} rows, variants={sorted(out.model_variant.unique())}")


if __name__ == "__main__":
    main()
