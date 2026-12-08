"""
Shared experiment protocol for every baseline, mirroring the GNN runner
(GNN/GCN_GAT_Graph2Vec_Assemble_InferenceFix/graph2vec_gcn_gat_assmble_parallelized_workers.py).

Everything that must match across models lives here: data files, splits, seeds,
the product list, the metric definitions and the results-CSV schema.  Each
baseline imports from this module instead of keeping its own copy, so the
result files line up row-for-row with the GNN CSVs (same products x seeds,
same test window, same columns).
"""

import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import Dataset

BASELINES_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(BASELINES_DIR, '..'))

# ── Data ────────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(REPO_DIR, 'dataset', 'data_andre_classified.feather')
TOP_DATA_PATH = os.path.join(REPO_DIR, 'dataset', 'top_12500.feather')
DATE_COL = 'date'
TARGET_COL = 'value'

# ── Splits (per product, counted back from the last day) ────────────────────
VAL_SIZE = 61
FORECAST_HORIZON = 153
TRAIN_SIZE = 761 - VAL_SIZE - FORECAST_HORIZON          # 547
LOOKBACK_WINDOW = 30

# ── Seeds and products ──────────────────────────────────────────────────────
SEEDS = [42, 1000, 26008, 555555, 213626, 907969, 5219788, 13451285, 23616558, 618626816]
PRODUCTS_TO_TEST = None   # None -> every (item_id, store_id) pair in TOP_DATA_PATH, sorted
PRODUCTS_END = 60         # keep PRODUCTS_TO_TEST[:60], as the GNN runner does

# ── Results schema (identical column order to the GNN CSVs) ─────────────────
GNN_COLUMNS = [
    "product_id", "store_id", "seed", "metric", "model_variant",
    "window_size", "step_size", "threshold", "percentile",
    "enable_edges", "enable_second_degree", "ablate_z", "node_feature_mode",
    "rmse", "mae", "bias", "r2_score", "pocid",
]


def load_data(path=DATA_PATH):
    """Load the sales frame sorted by (date, item_id, store_id), as the GNN runner does."""
    df = pd.read_feather(path)
    if DATE_COL in df.index.names:
        df = df.reset_index(drop=True) if DATE_COL in df.columns else df.reset_index()
    df = df.reset_index(drop=True)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    return df.sort_values([DATE_COL, 'item_id', 'store_id']).reset_index(drop=True)


def get_products(products=PRODUCTS_TO_TEST, end=PRODUCTS_END):
    """(item_id, store_id) pairs, built exactly like the GNN runner's PRODUCTS_TO_TEST."""
    if products is None:
        top_df = pd.read_feather(TOP_DATA_PATH)
        products = (top_df[['item_id', 'store_id']].drop_duplicates()
                    .sort_values(['item_id', 'store_id'])
                    .apply(lambda r: (int(r['item_id']), int(r['store_id'])), axis=1)
                    .tolist())
    products = list(products)
    if end is not None:
        products = products[:end]
    return products


def product_frame(df, item_id, store_id):
    """One product's rows sorted by date."""
    out = df[(df['item_id'] == item_id) & (df['store_id'] == store_id)].copy()
    return out.sort_values(DATE_COL).reset_index(drop=True)


def split_slices(n_rows):
    """(train_slice, val_slice, test_slice, test_start_idx) for a product with n_rows days."""
    test_start = n_rows - FORECAST_HORIZON
    val_start = test_start - VAL_SIZE
    train_start = val_start - TRAIN_SIZE
    if train_start < 0:
        raise ValueError(f"series too short ({n_rows} rows) for the {TRAIN_SIZE}/{VAL_SIZE}/"
                         f"{FORECAST_HORIZON} split")
    return (slice(train_start, val_start), slice(val_start, test_start),
            slice(test_start, None), test_start)


def compute_metrics(y_test, y_pred):
    """Same definitions as GNN/utils.py::compute_metrics -> (rmse, mae, bias, score, pocid)."""
    y_test = np.asarray(y_test, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    bias = float(np.mean(y_pred - y_test))
    score = 0.5 * rmse + 0.25 * mae + 0.25 * abs(bias)
    d_true, d_pred = np.diff(y_test), np.diff(y_pred)
    pocid = float(((d_true * d_pred) > 0).sum() / len(d_true)) if len(d_true) else 0.0
    return rmse, mae, bias, score, pocid


def gnn_row(item_id, store_id, seed, model_variant, rmse, mae, bias, score, pocid, **extra):
    """
    One results row in the GNN schema.  Graph-only columns stay empty.

    ``r2_score`` holds ``score`` (0.5*RMSE + 0.25*MAE + 0.25*|bias|) because that
    is what the GNN runner writes into that column for its baselines.
    Extra keyword fields (train_time, best_epoch, ...) go to the sidecar CSV only.
    """
    row = {c: np.nan for c in GNN_COLUMNS}
    row.update(product_id=int(item_id), store_id=int(store_id), seed=int(seed),
               model_variant=model_variant, rmse=rmse, mae=mae, bias=bias,
               r2_score=score, pocid=pocid)
    row.update(extra)
    return row


def save_results(rows, csv_path, append=False):
    """
    Write ``rows`` to ``csv_path`` with exactly the GNN columns.  Any extra fields
    (timings, best epoch) are written next to it as ``<name>_extra.csv``.
    """
    if not rows:
        return
    df = pd.DataFrame(rows)
    extra_cols = [c for c in df.columns if c not in GNN_COLUMNS]
    mode = 'a' if append else 'w'
    header = not (append and os.path.exists(csv_path))
    df[GNN_COLUMNS].to_csv(csv_path, mode=mode, header=header, index=False)
    if extra_cols:
        extra_path = csv_path.replace('.csv', '_extra.csv')
        header = not (append and os.path.exists(extra_path))
        df[['product_id', 'store_id', 'seed', 'model_variant'] + extra_cols].to_csv(
            extra_path, mode=mode, header=header, index=False)


# ── Direct multi-step windows (DLinear / PatchTST) ──────────────────────────
class DirectWindowDataset(Dataset):
    """
    ``series[i : i+L] -> series[i+L : i+L+H]`` plus a loss mask over the H targets.

    ``eval_from=None`` (training): every window lies inside ``series``; all targets count.

    ``eval_from=k`` (validation): every window with at least one target day in
    ``[k, len(series))``; only those days count.  The 153-day horizon is longer than
    the 61-day validation split, so no window has all its targets in validation:
      * windows ending inside the series reach validation with their LAST steps;
      * windows starting inside validation run past the series end with their
        FIRST steps in validation.  The days past the end are test days: they are
        zero-padded and masked, never read.
    Together they score every horizon step 1..H on validation days only.
    """

    def __init__(self, series, seq_len, pred_len, eval_from=None):
        self.n = len(series)
        self.seq_len, self.pred_len = seq_len, pred_len
        self.eval_from = eval_from
        if eval_from is None:
            self.series = np.asarray(series, dtype=np.float32)
            self.starts = list(range(0, self.n - seq_len - pred_len + 1))
        else:
            self.series = np.concatenate([np.asarray(series, dtype=np.float32),
                                          np.zeros(pred_len, dtype=np.float32)])
            first = max(0, eval_from - seq_len - pred_len + 1)
            self.starts = list(range(first, self.n - seq_len))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        i = self.starts[idx]
        t0 = i + self.seq_len
        x = self.series[i:t0, None]                                   # (L, 1)
        y = self.series[t0:t0 + self.pred_len, None]                  # (H, 1)
        mask = np.ones((self.pred_len, 1), dtype=np.float32)
        if self.eval_from is not None:
            days = np.arange(t0, t0 + self.pred_len)
            mask[(days < self.eval_from) | (days >= self.n), 0] = 0.0
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)


def masked_mse(pred, y, mask):
    """Mean squared error over the masked-in targets."""
    return ((pred - y) ** 2 * mask).sum() / mask.sum().clamp_min(1.0)
