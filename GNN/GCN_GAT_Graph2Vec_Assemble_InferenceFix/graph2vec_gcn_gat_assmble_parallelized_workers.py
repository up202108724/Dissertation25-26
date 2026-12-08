import os
import sys
import pickle
import itertools
import time
import csv as _csv_mod
import csv
import hashlib
import random
import subprocess
import threading
import glob as _glob_mod
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ── Paths & sys.path setup ─────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)                                          # local modules (inference, train, ...)
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, '..')))     # GNN/ (plots, utils, baselines)
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..')))  # repo root (Baselines/)

# Shared modules from GNN/
from plots import plot_results
from utils import (
    generate_exogenous_features, compute_metrics, neighbourhood_graph,
    compute_distances_1vsAll, compute_similarities_1vsAll, _save_node_features_csv
)

# Local (per-step) GCN/GAT modules.  The forward signature
# (pyg_batch, target_node_indices, ts_seq) -> (B, horizon, 1) is identical
# across all four variants, so a single inference / train / dataset serves them.
from node_feature_builders import (
    node_feature_width as _nf_width,
    resolve_feature_names,
)
# Paired dataset loaders — one per temporal head, mirroring the train_methods
# and inference_strategies pairing.  Both expose an identical positional
# signature (target_data, exog_data, lookback, pyg_graphs, graph_window_size)
# and an identical collate, so the runner stays head-agnostic via dispatch.
from gcn_lstm_dataset import (
    GCN_LSTMTimeSeriesDataset,
    collate_pyg_ts as collate_pyg_ts_lstm,
    build_pyg_graphs_from_nx_windows as build_pyg_graphs_lstm,
    nx_window_to_pyg as nx_window_to_pyg_lstm,
)
from gat_tdmlp_dataset import (
    GCNMLPTimeSeriesDataset,
    collate_pyg_ts as collate_pyg_ts_mlp,
    build_pyg_graphs_from_nx_windows as build_pyg_graphs_mlp,
    nx_window_to_pyg as nx_window_to_pyg_mlp,
)
from gcn_models import (
    SimpleGCNLSTMForecaster, SimpleGCNMLPForecaster,
    SimpleGATLSTMForecaster, SimpleGATMLPForecaster,
    SimpleGraph2VecLSTMForecaster, SimpleGraph2VecMLPForecaster,
)
# Step generators: one scaled prediction per next(), so a single product can be
# run to completion (observed neighbours) or all products stepped together
# (joint_recursive_rollout, NEIGHBOUR_FUTURES='predicted').
from inference_strategies import iter_gcn_mlp_perstep, iter_gcn_lstm_perstep
# Graph2Vec variants: frozen-embedding forecasters that ride the per-step
# pipeline by carrying each day's embedding as a 1-node graph feature.
from generate_graph2vecwithadaptativethreshold import load_or_generate_embeddings
from graph2vec_assemble import (
    iter_graph2vec_perstep,
    embedding_to_single_node_data,
)
from joint_rollout import make_prediction_panel, joint_recursive_rollout

from train_methods import train_gcn_lstm_model , train_gcn_mlpmodel
# Graph encoder + DLinear / PatchTST hybrids (same per-step contract).
from gcn_models_modern import GraphDLinearForecaster, GraphPatchTSTForecaster
# Static-graph variants (static_*): training-period consensus ego-graph.
from model_utils.review_baselines import training_window_range, build_static_consensus_graph


# ── Metric typing ──────────────────────────────────────────────────────────
DISTANCE_METRICS = {
    'euclidean', 'hamming', 'amplitude_offset', 'slope_consistency',
    'phase_invariance', 'dtw', 'cid', 'lorentzian', 'sbd', 'msm', 'edr', 'lcss',
    'manhattan', 'twed', 'erp', 'stid',
}
SIMILARITY_METRICS = {'pearson', 'spearman', 'kendall'}


def infer_metric_type(metric, metric_type=None):
    if metric_type is not None:
        if metric_type not in {'distance', 'similarity'}:
            raise ValueError("metric_type must be either 'distance' or 'similarity'")
        return metric_type
    if metric in DISTANCE_METRICS:
        return 'distance'
    if metric in SIMILARITY_METRICS:
        return 'similarity'
    raise ValueError(
        f"Metric {metric} not supported. "
        f"Distance metrics: {sorted(DISTANCE_METRICS)}; "
        f"similarity metrics: {sorted(SIMILARITY_METRICS)}"
    )


# ── Constants (same defaults as LSTM_GCN/main.py) ──────────────────────────
DATA_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, '../../dataset/data_andre_classified.feather'))
TOP_DATA_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, '../../dataset/top_12500.feather'))
DATE_COL = 'date'
TARGET_COL = 'value'


val_size = 61
forecast_horizon = 153
train_size = 761 - val_size - forecast_horizon
lookback_window = 30
BATCH_SIZE = 32


# Leave as None to run all (item_id, store_id) pairs found in DATA_PATH.
# Override with a list of tuples to run only a subset, e.g.:
#PRODUCTS_TO_TEST = [(26008, 6269)]
PRODUCTS_TO_TEST = None
EXOG_COLS_LSTM = [
    "day_of_week", "day_of_month", "week_of_year", "week_of_month",
    "month", "quarter", "is_weekend",
    #"lag_1", "lag_7",  "lag_30",
    #"rolling_mean_excl_7", "rolling_mean_excl_3", "rolling_mean_excl_5","rolling_mean_excl_15",
    "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end",
    "is_monday", "is_friday",
    "is_holiday", "is_thanksgiving", "is_black_friday",
    "is_christmas", "is_christmas_eve", "is_new_year_eve",
    "is_pre_holiday_1", "is_pre_holiday_2", "is_pre_holiday_3", "is_pre_holiday_7",
    "is_post_holiday_1", "is_post_holiday_2", "is_post_holiday_3", "is_post_holiday_7",
    "is_bridge_day",
]
EXOG_COLS_MLP = [
    # Cyclical Calendar Features 
    "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "dom_sin", "dom_cos", "wom_sin", "wom_cos", "month_sin", "month_cos", "quarter_sin", "quarter_cos", "woy_sin", "woy_cos",
 
    # Structural boundaries 
    "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end",
   
    # Trend Hint 
    "rolling_mean_excl_7",
   
 
    # Holidays & Events (Crucial)
    "is_holiday", "is_thanksgiving", "is_black_friday",
    "is_christmas", "is_christmas_eve", "is_new_year_eve",
    "is_bridge_day"
]
# Union of all exog columns — used by generate_exogenous_features so every
# feature is computed once; each variant subsets to its own list at runtime.
EXOG_COLS = list(dict.fromkeys(EXOG_COLS_LSTM + EXOG_COLS_MLP))
grid_configs = [
    #{'metric': 'spearman', 'thresholds': [0.634]},
    {'metric': 'cid', 'thresholds': [4.17]},
]

window_sizes              = [30]
step_sizes                = [1]
enable_edges_opts         = [True]
enable_second_degree_opts = [False]
USE_RESIDUALS  = False
MODEL_TYPE     = 'ridge'
EPOCHS         = 1000
PATIENCE       = 100
# Head-specific learning rates / dropout — the LSTM and MLP heads (and their
# overfit at different rates, so they are tuned separately.
LEARNING_RATE_LSTM = 0.001   # gcn_lstm / graph2vec_lstm / lstm ablation
LEARNING_RATE_MLP  = 0.0001   # gcn_mlp  / gat_mlp / graph2vec_mlp / mlp ablation
# GAT's multi-head attention destabilises at the LSTM-head default of 1e-3 (it was
# the worst-ranked LSTM variant), so gat_lstm trains at a gentler rate — see
# resolve_learning_rate().  gat_mlp keeps the MLP-head rate (1e-4), which is
# already low enough, so it is intentionally NOT overridden here.
LEARNING_RATE_GAT_LSTM = 0.0005   # gat_lstm only
HIDDEN_SIZE    = 32
NUM_LAYERS     = 1
DROPOUT_LSTM   = 0.0          # LSTM-head variants
DROPOUT_MLP    = 0.2          # MLP-head variants
# ReduceLROnPlateau toggle per head (applies to the gcn/gat/graph2vec variants).
# The MLP head is trained at a fixed LR (scheduler disabled); flip to True to
# re-enable.
USE_LR_SCHEDULER_LSTM = True
USE_LR_SCHEDULER_MLP  = False
D_G            = 16          # per-step graph embedding dim
SAVE_MODELS         = False
SAVE_PLOTS          = True
LEARNING_RATE_MODERN = 0.001     # graph + DLinear / PatchTST hybrids
DROPOUT_MODERN      = 0.2        # graph encoder + PatchTST of the DLinear/PatchTST hybrids
USE_LR_SCHEDULER_MODERN = True
# Static graph size: keep this many of the most persistent training-window
# neighbours.  None = density-matched to the product's mean dynamic
# neighbourhood size (see model_utils/review_baselines.build_static_consensus_graph).
STATIC_GRAPH_TOP_K = None
# ── Neighbour pool and neighbour futures ──────────────────────────────────
# NEIGHBOUR_POOL     'all'      every product in DATA_PATH is a candidate neighbour
#                    'targets'  only the evaluated products (PRODUCTS_TO_TEST[:PRODUCTS_END]),
#                               for the training graphs AND the inference rebuild
# NEIGHBOUR_FUTURES  'observed'  neighbours' test-period demand is read from the data
#                                (nowcasting / panel assumption)
#                    'predicted' joint rollout (joint_rollout.py): every pool product
#                                is forecast by its own trained model of the same
#                                variant and seed, and the step-s graphs are built
#                                from the step < s forecasts.  No test-period value
#                                of any product is read.  Needs NEIGHBOUR_POOL='targets',
#                                every pool product in one process (PARALLEL_MODE='seed'),
#                                and REDISTRIBUTE_STAGES = None.
# Results go to {metric}.csv for ('all', 'observed') and to
# {metric}_targetpool_{observed|predicted}.csv for the pool runs.
NEIGHBOUR_POOL    = 'targets'
NEIGHBOUR_FUTURES = 'predicted'
USE_EMBEDDINGS = True
SAVE_EMBEDDINGS = False
# Node feature mode for the GCN ego-graphs (must match across dataset build,
# inference patching and the ablation dummy-graph width):
#   'raw'      full window sequence as node features (width = window_size)
#   'stats'    8-dim statistical summary per node
#   'catch22'  22 catch22 shape/dynamics features (scale-invariant)
#   'catch24'  22 catch22 + DN_Mean + DN_Spread_Std (24-d; restores scale)
#   'catch24_minmax'  catch24 + min + max (26-d; explicit combo, no zero_fraction)
#   'catch24_minmaxlast'  catch24 + min + max + last (27-d; adds window's last value)
# Add new combinations in node_feature_builders._MODE_FEATURE_LISTS — every
# call site resolves through resolve_feature_names, so widths stay consistent.
node_feature_modes = ['catch24_minmaxlast']

def _node_feature_width(mode, window_size, extra_stats=True):
    """Node-feature dim for a given mode — used to size ablation dummy graphs.

    Resolves through the same ``resolve_feature_names`` used by the dataset
    build and inference patch, so the ablation width can never drift from the
    real feature layout.
    """
    names = resolve_feature_names(mode, extra_stats=extra_stats)
    return _nf_width(names, window_size=window_size)


# ── Model-architecture grid ────────────────────────────────────────────────
# The four assembled variants share the same per-step forward signature
# (pyg_batch, target_node_indices, ts_seq) -> (B, horizon, 1) and the same
# dataset / collate / inference, so the ONLY thing that changes per variant is
# the class constructed by build_forecaster().  Ablation (z=0) removes the
# graph branch entirely, collapsing GCN==GAT, so it is run once per head
# (lstm/mlp) via the dedicated graph-free models — see the dedup in the grid.
MODEL_VARIANTS   = ['graph2vec_lstm', 'graph2vec_mlp', 'gcn_lstm', 'gcn_mlp', 'gat_lstm', 'gat_mlp',
                    # Static consensus graph (training windows only), same encoders.
                    'static_gcn_lstm', 'static_gcn_mlp', 'static_gat_lstm', 'static_gat_mlp',
                    # Graph encoder + DLinear / PatchTST heads (vs dlinear / patchtst baselines).
                    'graph2vec_dlinear', 'gcn_dlinear', 'gat_dlinear',
                    'graph2vec_patchtst', 'gcn_patchtst', 'gat_patchtst']
ATTENTION_HEADS  = 4            # GAT attention heads (encoder layer 1)
MLP_HIDDEN_SIZES = (128,64)     # TimeDistributed-MLP head widths
STATIC_PREFIX    = 'static_'
MODERN_HEADS     = ('dlinear', 'patchtst')


def _variant_head(variant):
    """'lstm' | 'mlp' | 'dlinear' | 'patchtst' — the temporal head of a variant."""
    head = variant.rsplit('_', 1)[-1]
    if head not in ('lstm', 'mlp') + MODERN_HEADS:
        raise ValueError(f"cannot infer temporal head from variant {variant!r}")
    return head


def _data_head(variant):
    """Which dataset / collate / train / inference path a variant uses.

    DLinear / PatchTST hybrids share the LSTM path: same per-step dataset and
    recursive inference, and they read only the target column of ts_seq."""
    return 'mlp' if _variant_head(variant) == 'mlp' else 'lstm'


def _base_variant(variant):
    """Encoder/head variant with the static-graph prefix removed."""
    return variant[len(STATIC_PREFIX):] if variant.startswith(STATIC_PREFIX) else variant


def resolve_learning_rate(variant):
    """Per-variant learning rate.

    Defaults to the head rate (LSTM=1e-3, MLP=1e-4).  ``gat_lstm`` is the lone
    exception: its multi-head attention is sensitive to the LSTM-head default
    and trains at the gentler ``LEARNING_RATE_GAT_LSTM``.  ``gat_mlp`` is left
    on the MLP rate, which is already lower than the GAT override.
    """
    head = _variant_head(variant)
    if head in MODERN_HEADS:
        return LEARNING_RATE_MODERN
    if _base_variant(variant).startswith('gat') and head == 'lstm':
        return LEARNING_RATE_GAT_LSTM
    return LEARNING_RATE_LSTM if head == 'lstm' else LEARNING_RATE_MLP


def build_forecaster(variant, ablate_z, in_channels, ts_input_size):
    """
    Construct the forecaster for ``variant``.

    When ``ablate_z`` is True the graph branch is dropped entirely by using the
    dedicated graph-free model for the head type (GCN vs GAT is irrelevant once
    z is gone), giving a fair no-graph parameter count.  All returned models
    accept the same forward signature, so the caller is variant-agnostic.
    """
    head = _variant_head(variant)
    # Static-graph variants share the architecture of their dynamic sibling.
    variant = _base_variant(variant)
    if head in MODERN_HEADS:
        if ablate_z:
            raise ValueError("ablation of DLinear/PatchTST hybrids is the dlinear/patchtst baseline")
        cls = GraphDLinearForecaster if head == 'dlinear' else GraphPatchTSTForecaster
        return cls(
            encoder=variant.rsplit('_', 1)[0], in_channels=in_channels,
            lookback=lookback_window, hidden=HIDDEN_SIZE, d_g=D_G,
            dropout=DROPOUT_MODERN, attention_heads=ATTENTION_HEADS,
        )
    # LSTM and MLP heads are regularised separately (see globals).
    dropout = DROPOUT_LSTM if head == 'lstm' else DROPOUT_MLP
    
    if variant == 'graph2vec_lstm':
        return SimpleGraph2VecLSTMForecaster(
            in_channels=in_channels, d_g=D_G,
            lstm_input_size=ts_input_size, lstm_hidden=HIDDEN_SIZE,
            lstm_layers=NUM_LAYERS, horizon=1, dropout=dropout,
        )
    if variant == 'graph2vec_mlp':
        return SimpleGraph2VecMLPForecaster(
            in_channels=in_channels, d_g=D_G,
            ts_input_size=ts_input_size, hidden_sizes=MLP_HIDDEN_SIZES, lookback_window=lookback_window,
             horizon=1, dropout=dropout,
        )
    if variant == 'gcn_lstm':
        return SimpleGCNLSTMForecaster(
            in_channels=in_channels, gcn_hidden=HIDDEN_SIZE, d_g=D_G,
            lstm_input_size=ts_input_size, lstm_hidden=HIDDEN_SIZE,
            lstm_layers=NUM_LAYERS, horizon=1, dropout=dropout,
        )
    if variant == 'gat_lstm':
        return SimpleGATLSTMForecaster(
            in_channels=in_channels, gat_hidden=HIDDEN_SIZE, d_g=D_G,
            lstm_input_size=ts_input_size, lstm_hidden=HIDDEN_SIZE,
            lstm_layers=NUM_LAYERS, horizon=1, dropout=dropout,
            attention_heads=ATTENTION_HEADS,
        )
    if variant == 'gcn_mlp':
        return SimpleGCNMLPForecaster(
            in_channels=in_channels, gcn_hidden=HIDDEN_SIZE, d_g=D_G,
            ts_input_size=ts_input_size, lookback_window=lookback_window,
            hidden_sizes=MLP_HIDDEN_SIZES, horizon=1, dropout=dropout,
        )
    if variant == 'gat_mlp':
        return SimpleGATMLPForecaster(
            in_channels=in_channels, gat_hidden=HIDDEN_SIZE,
            gat_heads=ATTENTION_HEADS, d_g=D_G,
            ts_input_size=ts_input_size, lookback_window=lookback_window,
            hidden_sizes=MLP_HIDDEN_SIZES, horizon=1, dropout=dropout,
        )
    raise ValueError(f"Unknown model variant: {variant!r}")

# ── Diagnostic switches ───────────────────────────────────────────────────
# Grid of ablation modes to run in a single execution:
#   True  — GCN z-embedding zeroed (ablation)
#   False — full GCN+LSTM model
ABLATE_Z_VALUES = [False]
# Seeds for independent runs — each seed fully controls torch/numpy/random init.

SEEDS = [42, 1000, 26008, 555555,213626, 907969, 5219788, 13451285, 23616558, 618626816]
# Per-epoch diagnostics (||z||, Var(z), ‖∇gcn‖/‖∇lstm‖) are appended to
# this CSV.  Suffix "_ablation" is added automatically when ABLATE_Z=True.
DIAG_CSV_NAME  = "diagnostics.csv"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ── Parallelism config ──────────────────────────────────────────────────
# PARALLEL_MODE: "product" → one subprocess per product-shard (recommended)
#                "seed"    → one subprocess per seed (each handles all products)
# MAX_CONCURRENT caps simultaneous processes (Ryzen 7 5600X: 6 physical cores).
# N_PRODUCT_WORKERS: how many product shards to create (product mode only).
# PRODUCTS_END: only distribute PRODUCTS_TO_TEST[:PRODUCTS_END]; None = all.
#               Use to leave the last product(s) for a sequential run later.
# NO_MERGE=True skips merging the per-worker CSVs into the canonical {metric}.csv.
PARALLEL = True
PARALLEL_MODE = "seed"   # "seed" or "product"
MAX_CONCURRENT = 6
N_PRODUCT_WORKERS = 6       # product mode: products / N_PRODUCT_WORKERS each
PRODUCTS_END = 60           # exclude PRODUCTS_TO_TEST[60:] from the parallel run
NO_MERGE = False

# ── Re-distribute leftover shards from a previous run ────────────────────
# Narrow the product list to the leftover of one or more previous splits, then
# re-shard across N_PRODUCT_WORKERS so the remaining work fills every core
# instead of staying pinned to a few workers.  Each stage ``(num_workers,
# [worker_ids])`` is applied IN ORDER, each narrowing the list further via
# round-robin reconstruction.  Deterministic, so every new worker computes the
# identical subset before re-sharding.
#   (6, [2, 3]) → keep workers 2 and 3 of the first 6-way split  (20 products).
#   (6, [3])    → then keep only worker 3 of that subset          (3 products),
#                 used after worker 3 alone was interrupted mid-run.
# Resume skips units already finished, so only the ~23 pending units actually
# run.  Set REDISTRIBUTE_STAGES = None (or []) for a normal full run.
# Previous value (resume of the interrupted all-pool run): [(6, [2, 3]), (6, [3])]
REDISTRIBUTE_STAGES = None


def _results_stem(metric):
    """Results-CSV stem: ``{metric}`` for the original all-pool / observed setting,
    otherwise tagged so the pool runs never mix with (or resume from) it."""
    if NEIGHBOUR_POOL == 'all' and NEIGHBOUR_FUTURES == 'observed':
        return metric
    return f"{metric}_targetpool_{NEIGHBOUR_FUTURES}"


def _check_neighbour_config():
    if NEIGHBOUR_POOL not in ('all', 'targets'):
        raise ValueError(f"NEIGHBOUR_POOL must be 'all' or 'targets', got {NEIGHBOUR_POOL!r}")
    if NEIGHBOUR_FUTURES not in ('observed', 'predicted'):
        raise ValueError(f"NEIGHBOUR_FUTURES must be 'observed' or 'predicted', got {NEIGHBOUR_FUTURES!r}")
    if NEIGHBOUR_FUTURES == 'predicted':
        if NEIGHBOUR_POOL != 'targets':
            raise ValueError("NEIGHBOUR_FUTURES='predicted' needs NEIGHBOUR_POOL='targets' "
                             "(every pool product must have its own model)")
        if REDISTRIBUTE_STAGES:
            raise ValueError("NEIGHBOUR_FUTURES='predicted' needs REDISTRIBUTE_STAGES = None: "
                             "the joint rollout needs every pool product")
        if PARALLEL and PARALLEL_MODE != 'seed':
            raise ValueError("NEIGHBOUR_FUTURES='predicted' needs PARALLEL_MODE='seed': "
                             "product shards cannot see each other's forecasts")


# ──────────────────────────────────────────────────────────────────────────
# Per-day alignment helper
# ──────────────────────────────────────────────────────────────────────────
def _make_pad_graph(template: Data) -> Data:
    """Zero-valued single-node graph matching the feature width of ``template``."""
    in_feats = template.x.shape[1]
    return Data(
        x=torch.zeros(1, in_feats, dtype=torch.float32),
        edge_index=torch.tensor([[0], [0]], dtype=torch.long),
        edge_attr=torch.zeros(1, 1, dtype=torch.float32),
        num_nodes=1,
    )


def _align_pyg_windows_to_timeline(pyg_windows, window_size, step_size, T):
    """
    Convert the per-window PyG list (one Data per sliding window of width W)
    into a per-day list of length T where ``aligned[t]`` is the graph built
    *strictly before* day t (days t-W .. t-1).  This matches the
    GCNTimeSeriesDataset / Graph2Vec convention and is the pad that
    GUARANTEES no label leakage in the per-step variant (the graph chosen
    for the last lookback step never includes the label day).
    """
    if step_size != 1:
        raise NotImplementedError("Per-day alignment helper currently assumes step_size=1")

    pad = _make_pad_graph(pyg_windows[0])
    aligned = [pad] * window_size + list(pyg_windows)       # pad by W (not W-1)
    if len(aligned) < T:
        aligned += [aligned[-1]] * (T - len(aligned))
    else:
        aligned = aligned[:T]
    return aligned




# Recursive inference is imported from inference.py — the local duplicate
# was removed so that the leakage-safe (dynamic-lag) version is used.

# Exog columns whose value at day t is value[t-k] — must be recomputed from
# the model's own rolling forecast during recursive inference, otherwise the
# test-time series is contaminated with ground-truth lags from step >= 1.
LAG_K_BY_NAME = {"lag_1": 1, "lag_7": 7, "lag_30": 30}

# Any EXOG column whose name starts with this prefix is treated as a
# rolling_mean_excl_W feature (mean of the W RAW target values strictly
# preceding the day being predicted).  Same leakage profile as lags: must be
# recomputed from the rolling history during recursive inference.
ROLLING_MEAN_EXCL_PREFIX = "rolling_mean_excl_"


# ──────────────────────────────────────────────────────────────────────────
# Parallel launchers (one subprocess per product-shard or per seed)
# ──────────────────────────────────────────────────────────────────────────
def _merge_worker_csvs(metrics):
    """Merge per-worker ``{metric}_w*.csv`` files into the canonical ``{metric}.csv``."""
    for metric in metrics:
        partial_files = sorted(_glob_mod.glob(os.path.join(SCRIPT_DIR, f"{metric}_w*.csv")))
        if not partial_files:
            continue
        seen = set()
        rows = []
        header = None
        for p in partial_files:
            try:
                with open(p, newline="") as f:
                    reader = csv.DictReader(f)
                    header = reader.fieldnames or header
                    for row in reader:
                        key = (
                            row.get("product_id", ""), row.get("store_id", ""),
                            row.get("seed", ""), row.get("metric", ""),
                            row.get("model_variant", ""),
                            row.get("threshold", ""), row.get("ablate_z", ""),
                            row.get("node_feature_mode", ""),
                        )
                        if key not in seen:
                            seen.add(key)
                            rows.append(row)
            except Exception as e:
                print(f"  Warning: could not read {p}: {e}")
        if header is None:
            continue
        out_path = os.path.join(SCRIPT_DIR, f"{metric}.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Merged {len(rows)} rows from {len(partial_files)} files -> {out_path}")


def _spawn_workers(jobs, max_concurrent, metrics, no_merge=False):
    """
    Launch one subprocess per (worker_id, num_workers, extra_env) job, bounded
    to ``max_concurrent`` at a time, then optionally merge per-worker CSVs.
    """
    semaphore = threading.Semaphore(max_concurrent)
    results = {}
    threads = []

    def _run(wid, nw, extra_env, log_name):
        with semaphore:
            env = {
                **os.environ,
                "GCN_WORKER_ID": str(wid),
                "GCN_NUM_WORKERS": str(nw),
                # 1 thread each so the processes share cores cleanly instead of
                # all fighting for every core.
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTHONUNBUFFERED": "1",
                **extra_env,
            }
            cmd = [sys.executable, "-u", __file__]
            log_path = os.path.join(SCRIPT_DIR, log_name)
            print(f"[START] worker={wid}/{nw}  log={log_name}", flush=True)
            t0 = time.time()
            with open(log_path, "w", buffering=1) as log_fh:
                proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT,
                                        text=True, env=env)
                pid = proc.pid
                print(f"[RUN]   worker={wid} pid={pid}", flush=True)
                try:
                    rc = proc.wait()
                except KeyboardInterrupt:
                    proc.terminate()
                    proc.wait()
                    raise
            elapsed = time.time() - t0
            status = "OK" if rc == 0 else f"FAILED(rc={rc})"
            print(f"[DONE]  worker={wid} pid={pid}  {status}  {elapsed/60:.1f} min", flush=True)
            results[wid] = rc

    print(f"Spawning {len(jobs)} workers  |  max_concurrent={max_concurrent}")
    for wid, nw, extra_env, log_name in jobs:
        t = threading.Thread(target=_run, args=(wid, nw, extra_env, log_name), daemon=True)
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    failed = [w for w, rc in results.items() if rc != 0]
    print(f"\nCompleted {len(results)} workers.  Failed: {len(failed)}")
    for w in failed:
        print(f"  worker={w}  (check its log file)")

    if not no_merge:
        print(f"\nMerging partial CSVs -> {{metric}}.csv")
        _merge_worker_csvs(metrics)


def _run_parallel_products(num_workers, max_concurrent, metrics, no_merge=False):
    """One subprocess per disjoint product slice; each runs all SEEDS for its shard."""
    jobs = [
        (wid, num_workers, {}, f"log_worker{wid}_of{num_workers}.txt")
        for wid in range(num_workers)
    ]
    _spawn_workers(jobs, max_concurrent, metrics, no_merge=no_merge)


def _run_parallel_seeds(seeds, max_concurrent, metrics, no_merge=False):
    """One subprocess per seed; each handles all products for that single seed."""
    jobs = [
        (wid, 1, {"GCN_SEED": str(seed)}, f"log_seed{seed}.txt")
        for wid, seed in enumerate(seeds)
    ]
    _spawn_workers(jobs, max_concurrent, metrics, no_merge=no_merge)


# ──────────────────────────────────────────────────────────────────────────
# Main runner
# ──────────────────────────────────────────────────────────────────────────
def main():
    worker_id   = int(os.environ.get("GCN_WORKER_ID", "0"))
    num_workers = int(os.environ.get("GCN_NUM_WORKERS", "1"))

    # Limit PyTorch's intra-op thread pool to 1 when running as a product-shard
    # worker so the processes share the cores instead of all claiming them.
    if num_workers > 1:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    # ── Parallel launcher (coordinator only) ─────────────────────────────
    # Workers are identified by GCN_NUM_WORKERS > 1 (product mode) or by
    # GCN_SEED being set (seed mode).  The bare coordinator has neither.
    _check_neighbour_config()
    is_worker = num_workers > 1 or "GCN_SEED" in os.environ
    if PARALLEL and not is_worker:
        metrics = [_results_stem(c['metric']) for c in grid_configs]
        if PARALLEL_MODE == "seed":
            _run_parallel_seeds(
                seeds=SEEDS, max_concurrent=MAX_CONCURRENT,
                metrics=metrics, no_merge=NO_MERGE,
            )
        else:  # "product"
            _run_parallel_products(
                num_workers=N_PRODUCT_WORKERS, max_concurrent=MAX_CONCURRENT,
                metrics=metrics, no_merge=NO_MERGE,
            )
        return

    # Seed-mode workers run a single seed; product-mode workers run all SEEDS.
    seeds_to_run = ([int(os.environ["GCN_SEED"])] if "GCN_SEED" in os.environ
                    else list(SEEDS))

    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_feather(DATA_PATH)
    if DATE_COL in df.index.names:
        if DATE_COL in df.columns:
            df = df.reset_index(drop=True)
        else:
            df = df.reset_index()
    if df.index.name == DATE_COL:
        df = df.reset_index(drop=True)
    df = df.reset_index(drop=True)

    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values([DATE_COL, 'item_id', 'store_id']).reset_index(drop=True)
    df = generate_exogenous_features(df, date_col=DATE_COL, exog_cols=EXOG_COLS)
    full_df = df.copy()

    # Build the list of (item_id, store_id) pairs to iterate over
    global PRODUCTS_TO_TEST
    if PRODUCTS_TO_TEST is None:
        print(f"Loading top products from {TOP_DATA_PATH}...")
        top_df = pd.read_feather(TOP_DATA_PATH)
        PRODUCTS_TO_TEST = (
            top_df[["item_id", "store_id"]]
            .drop_duplicates()
            .sort_values(["item_id", "store_id"])
            .apply(lambda r: (int(r["item_id"]), int(r["store_id"])), axis=1)
            .tolist()
        )
        print(f"Running all {len(PRODUCTS_TO_TEST)} (item_id, store_id) pairs from dataset.")

    # Apply PRODUCTS_END so the last product(s) can be excluded from the
    # parallel run and handled sequentially later.
    if PRODUCTS_END is not None:
        PRODUCTS_TO_TEST = PRODUCTS_TO_TEST[:PRODUCTS_END]
    # Neighbour pool = the evaluated products, fixed BEFORE any redistribution
    # or sharding narrows the list this process evaluates.
    pool_items = [int(p) for p, _ in PRODUCTS_TO_TEST]

    # ── Re-distribution: narrow to the leftover of previous split(s), stage by
    # stage, preserving order so the subsequent re-shard stays balanced.  Runs
    # identically in every worker (deterministic), so all agree on the subset.
    if REDISTRIBUTE_STAGES:
        for _stage_nw, _stage_workers in REDISTRIBUTE_STAGES:
            keep_idx = sorted({
                i for w in _stage_workers
                for i in range(w, len(PRODUCTS_TO_TEST), _stage_nw)
            })
            PRODUCTS_TO_TEST = [PRODUCTS_TO_TEST[i] for i in keep_idx]
        print(f"[REDISTRIBUTE] Restricted to {len(PRODUCTS_TO_TEST)} products "
              f"via stages {REDISTRIBUTE_STAGES}.")

    # ── Product sharding (parallelism across workers) ────────────────────
    # Each worker processes a disjoint slice so multiple processes run
    # simultaneously without duplicating work.  Only applied in product mode
    # (num_workers > 1).  In seed mode num_workers==1 but worker_id is the seed
    # index (0..N-1), so slicing would wrongly drop the first worker_id products
    # (list[k::1] == list[k:]); every seed-worker must handle ALL products.
    n_products_total = len(PRODUCTS_TO_TEST)
    if num_workers > 1:
        PRODUCTS_TO_TEST = PRODUCTS_TO_TEST[worker_id::num_workers]
    print(f"Worker {worker_id}/{num_workers}: processing "
          f"{len(PRODUCTS_TO_TEST)} / {n_products_total} products  |  seeds={seeds_to_run}")

    cat_labels_dict = (
        full_df.drop_duplicates('item_id').set_index('item_id')['cat_label'].to_dict()
        if 'cat_label' in full_df.columns else {}
    )
    df_wide_global = full_df.pivot_table(
        index='item_id', columns=DATE_COL, values=TARGET_COL, aggfunc='sum'
    ).fillna(0)
    df_wide_global.columns = pd.to_datetime(df_wide_global.columns).strftime('%Y-%m-%d')
    if NEIGHBOUR_POOL == 'targets':
        missing = sorted(set(pool_items) - set(df_wide_global.index))
        if missing:
            raise ValueError(f"pool products missing from the data: {missing}")
        df_wide_global = df_wide_global.loc[pool_items]
    print(f"Neighbour pool: {NEIGHBOUR_POOL} ({len(df_wide_global)} products) | "
          f"neighbour futures: {NEIGHBOUR_FUTURES}")
    joint_mode = NEIGHBOUR_FUTURES == 'predicted'
    if joint_mode and len(PRODUCTS_TO_TEST) != len(pool_items):
        raise ValueError(f"joint rollout needs every pool product in this process: "
                         f"{len(PRODUCTS_TO_TEST)} of {len(pool_items)} assigned")
    # Pool runs train on different graphs: keep their checkpoints / diagnostics
    # / Graph2Vec embedding cache apart from the all-pool ones.
    pool_tag = "" if NEIGHBOUR_POOL == 'all' else f"_pool{len(pool_items)}"

    Lcols = len(df_wide_global.columns)
    global_train_start_idx = max(0, Lcols - forecast_horizon - val_size - train_size)
    global_val_start_idx   = Lcols - forecast_horizon - val_size

    # per-product StandardScaler fit on training window, applied to whole history
    product_scalers = {}
    train_df_wide = df_wide_global.iloc[:, global_train_start_idx:global_val_start_idx]
    df_wide_scaled = df_wide_global.copy()
    for item_id_iter in df_wide_global.index:
        z_scaler = StandardScaler()
        z_scaler.fit(train_df_wide.loc[item_id_iter].values.reshape(-1, 1))
        product_scalers[item_id_iter] = z_scaler
        df_wide_scaled.loc[item_id_iter] = z_scaler.transform(
            df_wide_global.loc[item_id_iter].values.reshape(-1, 1)
        ).flatten()

    # ── Per-worker CSV suffix (avoids concurrent-write races) ────────────
    # Each worker writes to its own {metric}_w{id}.csv; the coordinator merges
    # them into the canonical {metric}.csv after all workers finish.  Seed-mode
    # processes have num_workers==1 but still run concurrently (one per seed), so
    # they ALSO need a distinct shard — keyed on their unique GCN_WORKER_ID — or
    # they would race on the single {metric}.csv.  The "_w{id}" naming keeps both
    # the resume scan and _merge_worker_csvs globs ({metric}_w*.csv) working.
    is_seed_worker = "GCN_SEED" in os.environ
    worker_csv_suffix = f"_w{worker_id}" if (num_workers > 1 or is_seed_worker) else ""

    # ── Load already-completed rows for resumption ────────────────────────
    # A (product, store, seed, model_variant, …config…) already evaluated in
    # ANY shard is skipped (training + inference + CSV write).  We scan every
    # per-worker shard ``{metric}_w*.csv`` (e.g. cid_w0..cid_w4) AND the merged
    # ``{metric}.csv`` — not just this worker's own file — so a result written
    # by a different worker / earlier run is honoured here too.
    _done_keys: set = set()
    _resume_csvs: set = set()
    for _cfg in grid_configs:
        _m = _results_stem(_cfg['metric'])
        _resume_csvs.add(os.path.join(SCRIPT_DIR, f"{_m}.csv"))           # merged
        _resume_csvs.update(_glob_mod.glob(os.path.join(SCRIPT_DIR, f"{_m}_w*.csv")))  # all shards
    for _resume_csv in sorted(_resume_csvs):
        if not os.path.exists(_resume_csv):
            continue
        try:
            with open(_resume_csv, newline='') as _rf:
                for _row in csv.DictReader(_rf):
                    _done_keys.add((
                        _row.get("product_id", ""), _row.get("store_id", ""),
                        _row.get("seed", ""), _row.get("metric", ""),
                        _row.get("model_variant", ""),
                        _row.get("window_size", ""), _row.get("step_size", ""),
                        _row.get("threshold", ""), _row.get("percentile", ""),
                        _row.get("enable_edges", ""), _row.get("enable_second_degree", ""),
                        _row.get("ablate_z", ""), _row.get("node_feature_mode", ""),
                    ))
        except Exception as _re:
            print(f"[RESUME] Warning: could not read {_resume_csv}: {_re}")
    if _done_keys:
        print(f"[RESUME] Loaded {len(_done_keys)} completed entries from "
              f"{len([p for p in _resume_csvs if os.path.exists(p)])} CSV(s); "
              f"matching runs will be skipped.")

    # ── Timing bookkeeping ───────────────────────────────────────────────
    _timing_tag = _results_stem("")          # "" or "_targetpool_<mode>"
    timings_csv_path = os.path.join(SCRIPT_DIR, f"timings{_timing_tag}{worker_csv_suffix}.csv")
    product_times = []          # (product_id, store_id, seed, seconds)
    total_t0 = time.time()

    # ── Per-product graph cache ──────────────────────────────────────────
    # The neighbourhood-graph pipeline (similarity scan + PyG build + timeline
    # alignment + train/val/seed/future slicing) depends only on
    # (metric, threshold/pct, window, step, enable_edges, enable_second_degree,
    # node_feature_mode) for a given product — NOT on the seed or the model
    # variant.  Build each distinct config once per product and reuse it across
    # all seeds and all four variants.  Seeds for a product are processed
    # consecutively, so resetting on product change keeps memory bounded.
    _graph_cache = {}
    # Graph2Vec embeddings are seed-dependent, so this cache is keyed including
    # the seed (graph2vec_lstm/_mlp of one seed share); reset per product to
    # bound memory, mirroring _graph_cache.
    _graph2vec_cache = {}
    # Raw per-window NX graphs + threshold, shared by the dynamic and static
    # variants of one config so the similarity scan runs once per product.
    _nx_cache = {}
    _graph_cache_product = None

    # ── Progress tracking (this worker's shard only) ─────────────────────
    # Workers are independent subprocesses over disjoint product slices, so
    # PRODUCTS_TO_TEST here is already this worker's share. Each (product,
    # store, seed) is one work unit; we report done/remaining + ETA per worker
    # into this worker's own log file.
    total_units = len(PRODUCTS_TO_TEST) * len(seeds_to_run)
    units_done = 0

    def _is_done(resume_key):
        """Resume check.  In joint mode a (seed, variant, config) group is one
        rollout over every pool product, so it counts as done only when every
        product has its row; otherwise the whole group is retrained."""
        if not joint_mode:
            return resume_key in _done_keys
        return all((str(p), str(s)) + tuple(resume_key[2:]) in _done_keys
                   for p, s in PRODUCTS_TO_TEST)

    def _finalize_result(rec, forecast):
        """Metrics, plot bookkeeping and the CSV row for one (product, seed, variant)."""
        test = rec['test']
        valid_mask     = ~np.isnan(forecast)
        valid_test     = test[valid_mask]
        valid_forecast = np.array(forecast)[valid_mask]

        rmse = mae = bias = score = pocid = None
        try:
            rmse, mae, bias, score, pocid = compute_metrics(valid_test, valid_forecast)
        except Exception:
            if len(valid_test) > 0:
                rmse  = float(np.sqrt(mean_squared_error(valid_test, valid_forecast)))
                mae   = float(mean_absolute_error(valid_test, valid_forecast))
                bias  = float(np.mean(valid_forecast - valid_test))
                score = float(r2_score(valid_test, valid_forecast))

        inf_threshold = rec['inf_threshold']
        current_threshold = rec['current_threshold']
        current_percentile = rec['current_percentile']
        th_str = f"{inf_threshold:.4f}" if inf_threshold is not None else "N/A"
        param_str_label = (f"th:{current_threshold}" if rec['is_threshold_mode']
                           else f"pct:{current_percentile} (val:{th_str})")
        az_str = "ablation" if rec['ablate_z'] else "full"
        label_name = (f"{rec['model_variant']}|{param_str_label}|w:{rec['window_size']}"
                      f"|st:{rec['step_size']}|e:{rec['enable_edges']}"
                      f"|2nd:{rec['enable_second_degree']}|nf:{rec['node_feature_mode']}|az:{az_str}")

        res = rec['results']
        res['forecasts'][label_name]    = forecast
        res['train_losses'][label_name] = rec['train_losses']
        res['val_losses'][label_name]   = rec['val_losses']
        res['rmse'][label_name]         = rmse
        res['mae'][label_name]          = mae
        res['bias'][label_name]         = bias
        res['score'][label_name]        = score
        res['pocid'][label_name]        = pocid

        # Per-step neighbourhood size (graph variants only; empty for ablation).
        # Counts feed the dedicated plot_results panel; ids feed the hover.
        step_nbr_log = rec['step_nbr_log']
        if step_nbr_log:
            _sorted_log = sorted(step_nbr_log, key=lambda e: e['step'])
            res['neighbour_counts'][label_name] = [e['n_neighbours'] for e in _sorted_log]
            # Hover (keyed by threshold, variant-agnostic): last graph variant
            # for this threshold wins - they share the topology.
            if current_threshold is not None:
                rec['all_step_neighbours'][current_threshold] = {
                    e['step']: e['neighbours'] for e in _sorted_log
                }

        print(f"Finished {rec['model_variant']} product={rec['product_id']} "
              f"{rec['metric']} @ {rec['param_val']} -> RMSE: {rmse}")

        # In joint mode a partially finished group is recomputed in full; rows
        # already written by the earlier run are not duplicated.
        if joint_mode and rec['resume_key'] in _done_keys:
            return
        # ── Append to persistent CSV (per metric, per worker) ────
        csv_results_path = os.path.join(
            SCRIPT_DIR, f"{_results_stem(rec['metric'])}{worker_csv_suffix}.csv")
        file_exists = os.path.exists(csv_results_path)
        with open(csv_results_path, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists:
                writer.writerow([
                    "product_id", "store_id", "seed", "metric", "model_variant",
                    "window_size", "step_size", "threshold", "percentile",
                    "enable_edges", "enable_second_degree", "ablate_z",
                    "node_feature_mode",
                    "rmse", "mae", "bias", "r2_score", "pocid",
                ])
            writer.writerow([
                rec['product_id'], rec['store_id'], rec['seed'], rec['metric'],
                rec['model_variant'], rec['window_size'], rec['step_size'],
                current_threshold if current_threshold is not None else "",
                current_percentile if current_percentile is not None else "",
                rec['enable_edges'], rec['enable_second_degree'], rec['ablate_z'],
                rec['node_feature_mode'],
                rmse, mae, bias, score, pocid,
            ])

    def _plot_config(job):
        """Merged overlay plot of every variant of one (product, seed, metric)."""
        if not SAVE_PLOTS:
            return
        df_p, metric, product_id = job['df_p'], job['metric'], job['product_id']
        thresholds, percentiles = job['thresholds'], job['percentiles']
        train_index = df_p[DATE_COL][job['train_slice']].values
        val_index   = df_p[DATE_COL][job['val_slice']].values
        test_index  = df_p[DATE_COL][job['test_slice']].values

        # Group every (variant, ablate_z, threshold) result by (w, s) so a
        # single overlay shows all variants + their ablations together.
        # Each label_name already carries the variant, so labels stay unique.
        grouped_results = {}
        for (mv, az, pv, w, s), res_dicts in job['results_by_w_s'].items():
            gkey = (w, s)
            if gkey not in grouped_results:
                grouped_results[gkey] = {
                    'forecasts': {}, 'train_losses': {}, 'val_losses': {},
                    'rmse': {}, 'mae': {}, 'bias': {}, 'score': {}, 'pocid': {},
                    'neighbour_counts': {},
                }
            for k in grouped_results[gkey]:
                grouped_results[gkey][k].update(res_dicts[k])

        for (w, s), src in grouped_results.items():
            if not src['forecasts']:
                continue
            raw_str = ("_".join(map(str, thresholds))
                       if thresholds is not None and len(thresholds) > 0 and percentiles is None
                       else "_".join(map(str, percentiles)))
            values_str = hashlib.md5(raw_str.encode()).hexdigest()[:8]
            sub_dir = os.path.join(
                job['grid_search_plots_dir'], infer_metric_type(metric),
                f'window_{w}', f'step_{s}', f'item_{product_id}', values_str,
                f"exp_{job['seed']}",
            )
            os.makedirs(sub_dir, exist_ok=True)
            merged = {k: dict(v) for k, v in src.items()}
            merged_path = os.path.join(
                sub_dir, f"item_{product_id}_{_results_stem(metric)}_all_configs_merged.html",
            )
            print(f"Saving merged overlay plot to: {os.path.abspath(merged_path)}")
            plot_results(
                job['train'], job['val'], job['test'], merged['forecasts'],
                train_index, val_index, test_index,
                merged['train_losses'], merged['val_losses'],
                metric=metric, embedding_strategy='gcn_perstep',
                window_size=w, step_size=s, threshold=None, percentile=None,
                target_col=TARGET_COL,
                title=(f'GCN/GAT × LSTM/MLP vs Ablation (z=0) — {metric} | '
                       f'neighbours {NEIGHBOUR_POOL}/{NEIGHBOUR_FUTURES} | '
                       f'W={w} | S={s} | Item={product_id}'),
                save_path=merged_path,
                rmse=merged['rmse'], mae=merged['mae'],
                bias=merged['bias'], score=merged['score'],
                pocid=merged['pocid'],
                neighbour_series=job['neighbour_series'] or None,
                all_step_neighbours=job['all_step_neighbours'] or None,
                neighbour_counts=merged.get('neighbour_counts'),
            )

    # ── Joint rollout bookkeeping (NEIGHBOUR_FUTURES='predicted') ─────────
    # Phase A (the loop below) trains every pool product and leaves its rollout
    # as an unstarted step generator in _joint_groups; phase B (_flush_joint, at
    # each seed change and at the end) steps all products of a group together.
    _joint_groups = {}       # group key -> {'panel': DataFrame, 'members': [...]}
    _deferred_plots = []     # plot jobs waiting for their forecasts

    def _flush_joint():
        for gkey, grp in _joint_groups.items():
            print(f"\n[JOINT] rollout seed={gkey[0]} {gkey[1:]}: "
                  f"{len(grp['members'])} products x {forecast_horizon} steps")
            t0 = time.time()
            forecasts = joint_recursive_rollout(grp['members'], grp['panel'], forecast_horizon)
            print(f"[JOINT] done in {time.time() - t0:.1f} s")
            for m in grp['members']:
                _finalize_result(m['rec'], forecasts[m['product_id']])
        _joint_groups.clear()
        for job in _deferred_plots:
            _plot_config(job)
        _deferred_plots.clear()

    if joint_mode:
        # Seed-outer: one seed's 60 models are trained, then rolled out jointly.
        _units = [(p, s) for s in seeds_to_run for p in PRODUCTS_TO_TEST]
    else:
        _units = list(itertools.product(PRODUCTS_TO_TEST, seeds_to_run))
    _prev_seed = None

    for (product_id, store_id), seed in _units:
        if joint_mode and seed != _prev_seed and _joint_groups:
            _flush_joint()
        _prev_seed = seed
        if (product_id, store_id) != _graph_cache_product:
            _graph_cache = {}
            _graph2vec_cache = {}
            _nx_cache = {}
            _graph_cache_product = (product_id, store_id)
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32))
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        print(f"\n{'='*80}")
        print(f"PROCESSING PRODUCT {product_id} FOR STORE {store_id}  [Seed {seed}]")
        print(f"{'='*80}\n")

        # ── Outer-loop skip: bypass data loading if every expected result is done ──
        if _done_keys:
            def _check_all_done_for_product():
                for _c in grid_configs:
                    _m = _c['metric']
                    _ths = _c.get('thresholds', [None])
                    _pcs = _c.get('percentiles', [None])
                    _is_th = _ths is not None and _ths != [None]
                    _params = _ths if _is_th else _pcs
                    for _mv, _az, _pv, _w, _s, _ee, _esd, _nfm in itertools.product(
                        MODEL_VARIANTS, ABLATE_Z_VALUES, _params, window_sizes, step_sizes,
                        enable_edges_opts, enable_second_degree_opts, node_feature_modes,
                    ):
                        if _az and (_mv.startswith('gat') or _mv.startswith('graph2vec')
                                    or _mv.startswith(STATIC_PREFIX)
                                    or _variant_head(_mv) in MODERN_HEADS):
                            continue
                        if _az and _pv != _params[0]:
                            continue
                        if _az and _nfm != node_feature_modes[0]:
                            continue
                        _ct = str(_pv) if _is_th else ""
                        _cp = "" if _is_th else str(_pv)
                        _k = (str(product_id), str(store_id), str(seed), _m, _mv,
                              str(_w), str(_s), _ct, _cp,
                              str(_ee), str(_esd), str(_az), _nfm)
                        if not _is_done(_k):
                            return False
                return True
            if _check_all_done_for_product():
                print(f"[RESUME] All configs already done for product={product_id} "
                      f"store={store_id} seed={seed} — skipping.")
                units_done += 1
                continue

        df_p = (
            full_df[(full_df['item_id'] == product_id) & (full_df['store_id'] == store_id)]
            .sort_values(DATE_COL).reset_index(drop=True)
        )

        required_rows = forecast_horizon + val_size + train_size
        if len(df_p) < required_rows:
            print(f"Skipping Product {product_id} at Store {store_id}: "
                  f"Found {len(df_p)} rows, but {required_rows} are required.")
            continue

        test_start_idx  = len(df_p) - forecast_horizon
        val_start_idx   = test_start_idx - val_size
        train_start_idx = val_start_idx - train_size

        train_slice = slice(train_start_idx, val_start_idx)
        val_slice   = slice(val_start_idx,   test_start_idx)
        test_slice  = slice(test_start_idx,  None)

        train = df_p[TARGET_COL][train_slice].values
        val   = df_p[TARGET_COL][val_slice].values
        test  = df_p[TARGET_COL][test_slice].values

        scaler = MinMaxScaler()
        train_scaled = scaler.fit_transform(train.reshape(-1, 1)).flatten()
        val_scaled   = scaler.transform(val.reshape(-1, 1)).flatten()

        # Fit one scaler per head so each variant uses its own column set.
        exog_scalers_by_head = {}
        exog_train_by_head   = {}
        exog_val_by_head     = {}
        exog_test_by_head    = {}
        for _head, _cols in [('lstm', EXOG_COLS_LSTM), ('mlp', EXOG_COLS_MLP)]:
            if _cols:
                _sc = MinMaxScaler()
                exog_train_by_head[_head] = _sc.fit_transform(df_p[_cols][train_slice].values)
                exog_val_by_head[_head]   = _sc.transform(df_p[_cols][val_slice].values)
                exog_test_by_head[_head]  = _sc.transform(df_p[_cols][test_slice].values)
                exog_scalers_by_head[_head] = _sc
            else:
                exog_train_by_head[_head] = exog_val_by_head[_head] = exog_test_by_head[_head] = None
                exog_scalers_by_head[_head] = None
        product_t0 = time.time()

        best_models_dir_base  = os.path.join(SCRIPT_DIR, 'best_models')
        os.makedirs(best_models_dir_base,  exist_ok=True)

        # GCN+LSTM requires a graph for every config — no_emb baseline is dropped.
        all_configs = list(grid_configs)

        for config in all_configs:
            metric      = config['metric']
            thresholds  = config.get('thresholds',  [None])
            percentiles = config.get('percentiles', [None])

            results_by_w_s = {}
            _neighbour_series: dict = {}
            _all_step_neighbours: dict = {}  # step_idx -> neighbour IDs (every forecast step)

            is_threshold_mode = thresholds is not None and thresholds != [None]
            params   = thresholds if is_threshold_mode else percentiles
            
            grid_search_plots_dir = os.path.join(SCRIPT_DIR, 'grid_search_plots', f'seed_{seed}', f'product_{product_id}_store_{store_id}')
            os.makedirs(grid_search_plots_dir, exist_ok=True)

            iterator = itertools.product(
                MODEL_VARIANTS, ABLATE_Z_VALUES, params, window_sizes, step_sizes,
                enable_edges_opts, enable_second_degree_opts, node_feature_modes,
            )

            for (model_variant, ablate_z, param_val, window_size, step_size,
                 enable_edges, enable_second_degree, node_feature_mode) in iterator:
                # Ablation drops the graph branch, so GCN/GAT/Graph2Vec all
                # collapse to the same graph-free model.  Run ablation once per
                # head (via the gcn_* variants) and skip the redundant gat_* and
                # graph2vec_* ablations.
                if ablate_z and (model_variant.startswith('gat')
                                 or model_variant.startswith('graph2vec')
                                 or model_variant.startswith(STATIC_PREFIX)
                                 or _variant_head(model_variant) in MODERN_HEADS):
                    continue
                # When ablating, z is zeroed so the threshold has no effect on
                # the trained weights.  Skip all but the first threshold value.
                if ablate_z and param_val != params[0]:
                    continue
                if ablate_z and node_feature_mode != node_feature_modes[0]:
                    continue

                # Per-variant exog columns and pre-scaled data.
                _head         = _data_head(model_variant)    # data/train/inference path
                is_graph2vec  = model_variant.startswith('graph2vec')
                exog_cols     = EXOG_COLS_LSTM if _head == 'lstm' else EXOG_COLS_MLP
                exog_train_scaled = exog_train_by_head[_head]
                exog_val_scaled   = exog_val_by_head[_head]
                exog_test_scaled  = exog_test_by_head[_head]
                exog_scaler       = exog_scalers_by_head[_head]

                # Per-head dataset loader / collate / graph-builder (mirrors the
                # train_fn and inference dispatch).  Both datasets share an
                # identical positional signature and collate output.
                if _head == 'lstm':
                    DatasetClass    = GCN_LSTMTimeSeriesDataset
                    collate_fn      = collate_pyg_ts_lstm
                    build_graphs_fn = build_pyg_graphs_lstm
                else:
                    DatasetClass    = GCNMLPTimeSeriesDataset
                    collate_fn      = collate_pyg_ts_mlp
                    build_graphs_fn = build_pyg_graphs_mlp

                current_threshold  = param_val if is_threshold_mode else None
                current_percentile = param_val if not is_threshold_mode else None

                # ── Skip already-completed configs (resume support) ───────
                _ct_str = str(current_threshold)  if current_threshold  is not None else ""
                _cp_str = str(current_percentile) if current_percentile is not None else ""
                _resume_key = (
                    str(product_id), str(store_id), str(seed), metric, model_variant,
                    str(window_size), str(step_size), _ct_str, _cp_str,
                    str(enable_edges), str(enable_second_degree), str(ablate_z),
                    node_feature_mode,
                )
                if _is_done(_resume_key):
                    print(f"[RESUME] Skipping {model_variant} ablate_z={ablate_z} "
                          f"product={product_id} store={store_id} seed={seed}")
                    continue

                key = (model_variant, ablate_z, param_val, window_size, step_size)
                if key not in results_by_w_s:
                    results_by_w_s[key] = {
                        'forecasts': {}, 'train_losses': {}, 'val_losses': {},
                        'rmse': {}, 'mae': {}, 'bias': {}, 'score': {}, 'pocid': {},
                        'neighbour_counts': {},
                        'threshold': None,
                    }

                print(f"\n{'='*60}")
                param_str = (f"threshold={current_threshold}" if is_threshold_mode
                             else f"percentile={current_percentile}")
                print(f"Running Experiment: variant={model_variant}, ablate_z={ablate_z}, "
                      f"metric={metric}, {param_str}, "
                      f"window_size={window_size}, enable_edges={enable_edges}, "
                      f"2nd_degree={enable_second_degree}, node_features={node_feature_mode}")
                print(f"{'='*60}")

                # ── 1 & 2. Graph pipeline (skipped for ablation) ─────────
                metric_type = infer_metric_type(metric)
                # Graph2Vec inference needs the fitted embedding model; GCN/GAT
                # leave it None.  current_df_wide / product_offset are also set
                # by the graph2vec branch for the dynamic re-inference step.
                graph2vec_model = None
                static_graph_ctx = None      # set by the static GCN/GAT branch
                if ablate_z:
                    # GCN output is zeroed in forward(); building hundreds of
                    # sliding-window graphs would be pure waste.  Pass dummy
                    # single-node placeholder graphs instead.
                    fixed_threshold = None
                    results_by_w_s[key]['threshold'] = fixed_threshold
                    _dummy = Data(
                        x=torch.zeros(1, _node_feature_width(node_feature_mode, window_size),
                                      dtype=torch.float32),
                        edge_index=torch.tensor([[0], [0]], dtype=torch.long),
                        edge_attr=torch.zeros(1, 1, dtype=torch.float32),
                        num_nodes=1,
                    )
                    pyg_train         = [_dummy] * (val_start_idx  - train_start_idx)
                    pyg_val           = [_dummy] * (test_start_idx - val_start_idx)
                    pyg_seed_graphs   = [_dummy] * lookback_window
                    pyg_future_graphs = [_dummy] * forecast_horizon
                elif is_graph2vec:
                    # ── Graph2Vec branch ─────────────────────────────────────
                    # One frozen embedding per sliding window, carried as a
                    # 1-node graph so the per-step GCN dataset/collate/deque are
                    # reused verbatim.  Embeddings are seed-dependent (Doc2Vec
                    # seed) so the cache key includes the seed; graph2vec_lstm and
                    # graph2vec_mlp of the same seed share the embeddings.
                    distance_metrics = ['euclidean', 'manhattan', 'hamming', 'amplitude_offset',
                                        'slope_consistency', 'phase_invariance', 'dtw', 'cid',
                                        'lorentzian', 'sbd', 'msm', 'edr', 'lcss']
                    current_df_wide = df_wide_scaled if metric in distance_metrics else df_wide_global
                    T_global       = current_df_wide.shape[1]
                    product_offset = T_global - len(df_p)

                    g2v_key = (metric, param_val, window_size, step_size,
                               enable_edges, enable_second_degree, seed)
                    cached = _graph2vec_cache.get(g2v_key)
                    if cached is None:
                        (graph_embeddings, graph2vec_model, _g2v_csv,
                         _g2v_bt, _g2v_et, fixed_threshold) = load_or_generate_embeddings(
                            product_id=product_id,
                            metric=metric,
                            metric_type=metric_type,
                            window_size=window_size,
                            step_size=step_size,
                            threshold=current_threshold if is_threshold_mode else None,
                            percentile=current_percentile if not is_threshold_mode else None,
                            dimensions=D_G,
                            enable_edges_within_star=enable_edges,
                            enable_second_degree=enable_second_degree,
                            use_residuals=USE_RESIDUALS,
                            model_type=MODEL_TYPE,
                            seed=seed,
                            df=current_df_wide,
                            cat_labels=cat_labels_dict,
                            train_end_idx=global_val_start_idx,
                            save_embeddings=False,
                            # pool runs must never load an all-pool embedding cache
                            run_id=pool_tag[1:] or None,
                        )
                        print(f"Resolved graph2vec threshold={current_threshold}: {fixed_threshold}")

                        # one 1-node graph per sliding window (embedding = node feature)
                        pyg_windows = [
                            embedding_to_single_node_data(graph_embeddings[i], target_label=product_id)
                            for i in range(len(graph_embeddings))
                        ]
                        pyg_aligned_global = _align_pyg_windows_to_timeline(
                            pyg_windows, window_size=window_size,
                            step_size=step_size, T=T_global,
                        )
                        pyg_train = pyg_aligned_global[product_offset + train_start_idx:
                                                       product_offset + val_start_idx]
                        pyg_val   = pyg_aligned_global[product_offset + val_start_idx:
                                                       product_offset + test_start_idx]
                        seed_start = product_offset + test_start_idx - lookback_window
                        seed_end   = product_offset + test_start_idx
                        pyg_seed_graphs = pyg_aligned_global[seed_start:seed_end]
                        # Future graphs are recomputed dynamically at inference
                        # (from the model's own predictions); kept only for API
                        # symmetry with the GCN path — the graph2vec inference
                        # ignores them.
                        fut_start = product_offset + test_start_idx
                        fut_end   = fut_start + forecast_horizon
                        pyg_future_graphs = pyg_aligned_global[fut_start:fut_end]

                        _graph2vec_cache[g2v_key] = {
                            'fixed_threshold':   fixed_threshold,
                            'graph2vec_model':   graph2vec_model,
                            'pyg_train':         pyg_train,
                            'pyg_val':           pyg_val,
                            'pyg_seed_graphs':   pyg_seed_graphs,
                            'pyg_future_graphs': pyg_future_graphs,
                        }
                        cached = _graph2vec_cache[g2v_key]
                    else:
                        print(f"Reusing cached graph2vec embeddings for {g2v_key}")

                    fixed_threshold   = cached['fixed_threshold']
                    graph2vec_model   = cached['graph2vec_model']
                    pyg_train         = cached['pyg_train']
                    pyg_val           = cached['pyg_val']
                    pyg_seed_graphs   = cached['pyg_seed_graphs']
                    pyg_future_graphs = cached['pyg_future_graphs']
                    results_by_w_s[key]['threshold'] = fixed_threshold
                else:
                    # ── 1. Resolve wide matrix / compute func (cheap, per-iter) ──
                    distance_metrics = ['euclidean', 'manhattan', 'hamming', 'amplitude_offset',
                                        'slope_consistency', 'phase_invariance', 'dtw', 'cid',
                                        'lorentzian', 'sbd', 'msm', 'edr', 'lcss']
                    current_df_wide = df_wide_scaled if metric in distance_metrics else df_wide_global
                    compute_func = (compute_distances_1vsAll if metric_type == 'distance'
                                    else compute_similarities_1vsAll)
                    T_global       = current_df_wide.shape[1]
                    product_offset = T_global - len(df_p)

                    # ── 2. Build (or reuse) seed-/variant-independent graphs ──
                    # The key holds everything the graph pipeline depends on; it
                    # deliberately excludes the seed and the model variant, so the
                    # first non-ablation variant of the first seed builds the
                    # graphs and every later seed × variant reuses them.
                    is_static = model_variant.startswith(STATIC_PREFIX)
                    graph_key = (metric, param_val, window_size, step_size,
                                 enable_edges, enable_second_degree, node_feature_mode,
                                 is_static)
                    cached = _graph_cache.get(graph_key)
                    if cached is None:
                        # ── Build per-window NX graphs (shared static/dynamic) ──
                        nx_key = graph_key[:6]
                        if nx_key not in _nx_cache:
                            _nx_cache[nx_key] = neighbourhood_graph(
                                product_id=product_id,
                                df=current_df_wide,
                                metric=metric,
                                metric_type=metric_type,
                                window_size=window_size,
                                compute_func=compute_func,
                                threshold=current_threshold if is_threshold_mode else None,
                                percentile=current_percentile if not is_threshold_mode else None,
                                step_size=step_size,
                                cat_labels=cat_labels_dict,
                                plot_dir=None,
                                residuals=USE_RESIDUALS,
                                enable_edges_within_star=enable_edges,
                                enable_second_degree=enable_second_degree,
                                train_end_idx=global_val_start_idx,
                            )
                        nx_graphs, fixed_threshold = _nx_cache[nx_key]
                        print(f"Resolved graph threshold={current_threshold}: {fixed_threshold}")

                        # Static variant: one consensus ego-graph from the windows
                        # that lie entirely in this product's training period,
                        # reused for every day (node features still roll).
                        static_graph = None
                        if is_static:
                            _w0, _w1 = training_window_range(
                                product_offset + train_start_idx,
                                product_offset + val_start_idx,
                                window_size, step_size,
                            )
                            static_graph = build_static_consensus_graph(
                                nx_graphs, product_id, _w0, _w1,
                                top_k=STATIC_GRAPH_TOP_K,
                            )
                            print(f"[static] graph over windows [{_w0}, {_w1}): "
                                  f"{static_graph.degree(product_id)} neighbours, "
                                  f"{static_graph.number_of_edges()} edges, persistence "
                                  f"{[round(p, 2) for p in static_graph.graph['persistence']]}")
                            nx_graphs = [static_graph] * len(nx_graphs)

                        # ── NX -> per-window PyG, align to timeline (per-day) ──
                        pyg_windows = build_graphs_fn(
                            nx_graphs, current_df_wide, product_id,
                            window_size=window_size, step_size=step_size,
                            node_feature_mode=node_feature_mode,
                        )
                        # Same filename for static / pool runs: dump only the
                        # all-pool dynamic graphs so it is never overwritten.
                        if not is_static and not pool_tag:
                            _save_node_features_csv(
                                pyg_windows, product_id, store_id, metric,
                                fixed_threshold, window_size, node_feature_mode, SCRIPT_DIR,
                            )
                        pyg_aligned_global = _align_pyg_windows_to_timeline(
                            pyg_windows, window_size=window_size,
                            step_size=step_size, T=T_global,
                        )
                        pyg_train = pyg_aligned_global[product_offset + train_start_idx:
                                                       product_offset + val_start_idx]
                        pyg_val   = pyg_aligned_global[product_offset + val_start_idx:
                                                       product_offset + test_start_idx]
                        # Inference seed: the L per-day graphs ending at the last validation day.
                        seed_start = product_offset + test_start_idx - lookback_window
                        seed_end   = product_offset + test_start_idx
                        pyg_seed_graphs = pyg_aligned_global[seed_start:seed_end]
                        # Future graphs aligned to each forecast day t in [test_start, test_start+H)
                        fut_start = product_offset + test_start_idx
                        fut_end   = fut_start + forecast_horizon
                        pyg_future_graphs = pyg_aligned_global[fut_start:fut_end]

                        _graph_cache[graph_key] = {
                            'fixed_threshold':   fixed_threshold,
                            'pyg_train':         pyg_train,
                            'pyg_val':           pyg_val,
                            'pyg_seed_graphs':   pyg_seed_graphs,
                            'pyg_future_graphs': pyg_future_graphs,
                            'static_graph':      static_graph,
                        }
                        cached = _graph_cache[graph_key]
                    else:
                        print(f"Reusing cached graphs for {graph_key}")

                    fixed_threshold   = cached['fixed_threshold']
                    pyg_train         = cached['pyg_train']
                    pyg_val           = cached['pyg_val']
                    pyg_seed_graphs   = cached['pyg_seed_graphs']
                    pyg_future_graphs = cached['pyg_future_graphs']
                    static_graph_ctx  = cached['static_graph']
                    results_by_w_s[key]['threshold'] = fixed_threshold

                # ── 3. Datasets / loaders (PER-STEP) ─────────────────────
                # Positional construction: both heads share the signature
                # (target_data, exog_data, lookback, pyg_graphs, graph_window_size).
                # LSTM names the 3rd arg seq_length, MLP names it lookback_window.
                use_pin_memory = torch.cuda.is_available()
                train_dataset = DatasetClass(
                    train_scaled,
                    exog_train_scaled if exog_cols else None,
                    lookback_window,
                    pyg_train,
                    graph_window_size=window_size,
                )
                train_loader = DataLoader(
                    train_dataset, batch_size=BATCH_SIZE, shuffle=False,
                    pin_memory=use_pin_memory, collate_fn=collate_fn,
                )
                val_dataset = DatasetClass(
                    val_scaled,
                    exog_val_scaled if exog_cols else None,
                    lookback_window,
                    pyg_val,
                    graph_window_size=window_size,
                )
                val_loader = DataLoader(
                    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                    pin_memory=use_pin_memory, collate_fn=collate_fn,
                )

                # ── 4. Model + optimiser ─────────────────────────────────
                in_channels     = pyg_train[0].x.shape[1]    # depends on node_feature_mode (e.g. 24 for catch24)
                lstm_input_size = 1 + (len(exog_cols) if exog_cols else 0)
                # Re-seed so each variant's init is independent of the models
                # built before it in this iteration (decouples LSTM/MLP variants
                # so changing one head never perturbs the other's results).
                torch.manual_seed(seed)
                np.random.seed(seed % (2**32))
                random.seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                model = build_forecaster(
                    model_variant, ablate_z, in_channels, lstm_input_size,
                ).to(device)
                model.ablate_z = ablate_z
                criterion  = nn.MSELoss()
                criterion2 = nn.MSELoss()
                lr_for_variant = resolve_learning_rate(model_variant)
                optimizer  = torch.optim.AdamW(model.parameters(), lr=lr_for_variant)
                # Scheduler is per-head: the MLP head trains at a fixed LR
                # (USE_LR_SCHEDULER_MLP=False) while the LSTM head keeps
                # ReduceLROnPlateau.  train_gcn_*model tolerates scheduler=None.
                use_scheduler = (USE_LR_SCHEDULER_MODERN if _variant_head(model_variant) in MODERN_HEADS
                                 else USE_LR_SCHEDULER_LSTM if _head == 'lstm'
                                 else USE_LR_SCHEDULER_MLP)
                if use_scheduler:
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode='min', factor=0.5, patience=PATIENCE // 3,
                    )
                else:
                    scheduler = None

                # ── 5. Checkpoint paths (PER-STEP tag) ───────────────────
                model_dir_label = (f"th{current_threshold}" if is_threshold_mode
                                   else f"pct{current_percentile}")
                best_models_dir = os.path.join(
                    best_models_dir_base, str(window_size), str(step_size),
                    metric, model_dir_label,
                )
                os.makedirs(best_models_dir, exist_ok=True)

                prefix_star = "" if enable_edges else "star_"
                if enable_second_degree:
                    prefix_star = "2nddegree_" + prefix_star
                res_tag = f"_res_{MODEL_TYPE}" if USE_RESIDUALS else ""
                param_label = (f"th_{current_threshold}" if is_threshold_mode
                               else f"pct_{current_percentile}")
                base_name = (
                    f"best_{model_variant}_perstep_{prefix_star}{product_id}_{metric}"
                    f"_w{window_size}_s{step_size}_{param_label}_nf{node_feature_mode}{res_tag}{pool_tag}_exp{seed}"
                )
                best_model_path = os.path.join(best_models_dir, f"{base_name}.pth")
                history_path    = os.path.join(best_models_dir, f"{base_name}_history.pkl")
                print(f"Resolved checkpoint: {best_model_path}")

                # ── 6. Train (or reload) ─────────────────────────────────
                if os.path.exists(best_model_path) and os.path.exists(history_path):
                    print(f"Loading existing model from {best_model_path}...")
                    model.load_state_dict(torch.load(best_model_path, map_location=device))
                    with open(history_path, 'rb') as f:
                        history = pickle.load(f)
                        train_losses = history['train_losses']
                        val_losses   = history['val_losses']
                else:
                    print("Training new per-step GCN+LSTM model...")
                    diag_suffix = "_ablation" if ablate_z else ""
                    # Per-product diagnostics folder:
                    # diagnostics/<product_id>/diagnostics[_ablation].csv
                    product_diag_dir = os.path.join(
                        SCRIPT_DIR, "diagnostics", str(product_id),
                    )
                    os.makedirs(product_diag_dir, exist_ok=True)
                    diag_csv_path = os.path.join(
                        product_diag_dir,
                        DIAG_CSV_NAME.replace(
                            ".csv", f"_{model_variant}{diag_suffix}{pool_tag}_exp{seed}.csv"
                        ),
                    )
                    # Mean number of edges per training window — characterises
                    # how "dense" the graph is at the current threshold.
                    # edge_index has shape (2, num_edges); each undirected
                    # edge appears twice, so we divide by 2.
                    num_edges_per_window = [
                        int(g.edge_index.shape[1] // 2) for g in pyg_train
                    ]
                    num_edges_mean = (
                        float(np.mean(num_edges_per_window))
                        if num_edges_per_window else 0.0
                    )
                    diag_meta = {
                        "product_id": product_id,
                        "store_id": store_id,
                        "metric": metric,
                        "window_size": window_size,
                        "step_size": step_size,
                        "threshold": current_threshold,
                        "percentile": current_percentile,
                        "enable_edges": enable_edges,
                        "enable_second_degree": enable_second_degree,
                        "num_edges_mean": num_edges_mean,
                    }
                    train_fn = (train_gcn_lstm_model if _data_head(model_variant) == 'lstm'
                                else train_gcn_mlpmodel)
                    model, train_losses, val_losses, best_epoch, train_time = train_fn(
                        seed=seed,
                        epochs=EPOCHS, model=model,
                        train_loader=train_loader, val_loader=val_loader,
                        criterion=criterion, criterion2=criterion2,
                        optimizer=optimizer, device=device,
                        best_model_path=best_model_path if SAVE_MODELS else None,
                        scheduler=scheduler, patience=PATIENCE,
                        diag_csv_path=diag_csv_path, diag_meta=diag_meta,
                    )
                    if SAVE_MODELS:
                        with open(history_path, 'wb') as f:
                            pickle.dump({
                                'train_losses': train_losses, 'val_losses': val_losses,
                                'best_epoch': best_epoch, 'train_time': train_time,
                            }, f)

                if SAVE_MODELS and os.path.exists(best_model_path):
                    print(f"Loading best weights from {best_model_path} for inference...")
                    model.load_state_dict(torch.load(best_model_path, map_location=device))

                # ── 7. Recursive inference (PER-STEP) ────────────────────
                inf_threshold = fixed_threshold
                print("Running Inference...")

                # LSTM seed: last L target values of val, exog rows aligned so last row = exog_test[0]
                if exog_cols:
                    exog_seed_rows = np.vstack([
                        exog_val_scaled[-(lookback_window - 1):],
                        exog_test_scaled[0:1],
                    ])
                    ts_seed = np.column_stack([
                        val_scaled[-lookback_window:].reshape(-1, 1),
                        exog_seed_rows,
                    ]).astype(np.float32)
                else:
                    ts_seed = val_scaled[-lookback_window:].reshape(-1, 1).astype(np.float32)

                # Build position->k map for the lag columns present in exog_cols
                lag_col_indices = {
                    exog_cols.index(name): k
                    for name, k in LAG_K_BY_NAME.items()
                    if name in exog_cols
                }
                # Build position->W map for rolling_mean_excl_W columns
                rolling_mean_excl_col_indices = {}
                for i, name in enumerate(exog_cols):
                    if name.startswith(ROLLING_MEAN_EXCL_PREFIX):
                        try:
                            W = int(name[len(ROLLING_MEAN_EXCL_PREFIX):])
                        except ValueError:
                            continue
                        rolling_mean_excl_col_indices[i] = W
                # Raw history that ends at the day BEFORE the first forecast step
                target_history_unscaled = np.concatenate([train, val]).astype(np.float32)

                # Extract target-node initial window in the same scale as current_df_wide
                # so that the per-step recursive forecaster can patch future_graphs[i].x[0]
                # with the model's own rolling predictions (avoids test-period leakage).
                initial_target_window = None
                target_z_scaler = None
                if not ablate_z and product_id in current_df_wide.index:
                    _tw_start = max(0, product_offset + test_start_idx - window_size)
                    initial_target_window = current_df_wide.loc[product_id].values[
                        _tw_start: product_offset + test_start_idx
                    ].astype(np.float32)
                    if metric_type == 'distance' and product_id in product_scalers:
                        # predictions come out of MinMaxScaler; convert to z-score
                        # to match df_wide_scaled space used for distance metrics.
                        target_z_scaler = product_scalers[product_id]

                # Leak-safe per-step graph rebuild context for the GCN/GAT heads.
                # Mirrors the Graph2Vec dynamic rebuild: at each step the ego-graph
                # is rebuilt from window [d-W, d-1] with the target row = the
                # model's own rolling predictions and every neighbour observed.
                # None under ablation or for the graph2vec heads (which rebuild
                # via iter_graph2vec_perstep instead).
                # Panel the rollout reads the NEIGHBOURS from: the observed data,
                # or in joint mode a panel shared by every pool product of this
                # (seed, variant, config) whose test columns get filled with the
                # products' own forecasts step by step (joint_rollout.py).
                rollout_df_wide = None if ablate_z else current_df_wide
                joint_grp = None
                first_forecast_col = product_offset + test_start_idx
                if joint_mode and not ablate_z:
                    joint_key = (seed, metric, model_variant, param_val, window_size, step_size,
                                 enable_edges, enable_second_degree, node_feature_mode)
                    joint_grp = _joint_groups.get(joint_key)
                    if joint_grp is None:
                        joint_grp = _joint_groups[joint_key] = {
                            'panel': make_prediction_panel(current_df_wide, first_forecast_col),
                            'first_forecast_col': first_forecast_col,
                            'members': [],
                        }
                    if joint_grp['first_forecast_col'] != first_forecast_col:
                        raise ValueError(
                            f"product {product_id} starts forecasting at column {first_forecast_col}, "
                            f"the joint panel at {joint_grp['first_forecast_col']}: "
                            "all pool products must share the test period")
                    rollout_df_wide = joint_grp['panel']

                gcn_rebuild_ctx = None
                if not ablate_z and not is_graph2vec and initial_target_window is not None:
                    gcn_rebuild_ctx = dict(
                        df_wide=rollout_df_wide,
                        cat_labels=cat_labels_dict,
                        target_id=product_id,
                        metric=metric,
                        metric_type=metric_type,
                        compute_func=compute_func,
                        fixed_threshold=fixed_threshold,
                        graph_window_size=window_size,
                        first_forecast_col=product_offset + test_start_idx,
                        enable_edges_within_star=enable_edges,
                        enable_second_degree=enable_second_degree,
                        node_feature_mode=node_feature_mode,
                        static_graph=static_graph_ctx,
                        nx_to_pyg=(nx_window_to_pyg_lstm
                                   if _data_head(model_variant) == 'lstm'
                                   else nx_window_to_pyg_mlp),
                    )

                # Per-step neighbourhood log (n_neighbours / ids per forecast
                # step).  Populated by the rebuild path of every graph variant
                # (GCN/GAT/Graph2Vec); stays empty for ablation (no graph branch).
                _step_nbr_log: list = []

                if is_graph2vec:
                    # Graph2Vec inference rebuilds the dynamic graph from the
                    # model's own rolling prediction each step and re-infers the
                    # embedding (the frozen pre-built future graphs would leak the
                    # target's actual future values).  Head-agnostic: the LSTM and
                    # MLP graph2vec models share the forward contract.
                    steps = iter_graph2vec_perstep(
                        model=model,
                        ts_seed=ts_seed,
                        initial_graphs=pyg_seed_graphs,
                        exog_test_scaled=exog_test_scaled if exog_cols else None,
                        scaler=scaler,
                        horizon=forecast_horizon,
                        device=device,
                        graph2vec_model=graph2vec_model,
                        df_wide=rollout_df_wide,
                        cat_labels=cat_labels_dict,
                        target_id=product_id,
                        metric=metric,
                        fixed_threshold=fixed_threshold,
                        graph_window_size=window_size,
                        first_forecast_col=product_offset + test_start_idx,
                        target_seed_window_dfscale=initial_target_window,
                        enable_edges_within_star=enable_edges,
                        enable_second_degree=enable_second_degree,
                        target_df_scaler=target_z_scaler,
                        target_history_unscaled=target_history_unscaled if exog_cols else None,
                        lag_col_indices=lag_col_indices if exog_cols else None,
                        rolling_mean_excl_col_indices=rolling_mean_excl_col_indices if exog_cols else None,
                        exog_scaler=exog_scaler if exog_cols else None,
                        neighbour_log_out=_step_nbr_log,
                    )
                elif _data_head(model_variant) == 'lstm':
                    steps = iter_gcn_lstm_perstep(
                        model=model,
                        ts_seed=ts_seed,
                        initial_graphs=pyg_seed_graphs,
                        future_graphs=pyg_future_graphs,
                        exog_test_scaled=exog_test_scaled if exog_cols else None,
                        scaler=scaler,
                        horizon=forecast_horizon,
                        device=device,
                        target_history_unscaled=target_history_unscaled if exog_cols else None,
                        lag_col_indices=lag_col_indices if exog_cols else None,
                        rolling_mean_excl_col_indices=rolling_mean_excl_col_indices if exog_cols else None,
                        exog_scaler=exog_scaler if exog_cols else None,
                        initial_target_window=initial_target_window,
                        target_z_scaler=target_z_scaler,
                        node_feature_mode=node_feature_mode,
                        rebuild_ctx=gcn_rebuild_ctx,
                        neighbour_log_out=_step_nbr_log,
                    )
                else:
                    steps = iter_gcn_mlp_perstep(
                        model=model,
                        ts_seed=ts_seed,
                        initial_graphs=pyg_seed_graphs,
                        future_graphs=pyg_future_graphs,
                        exog_test_scaled=exog_test_scaled if exog_cols else None,
                        scaler=scaler,
                        horizon=forecast_horizon,
                        device=device,
                        target_history_unscaled=target_history_unscaled if exog_cols else None,
                        lag_col_indices=lag_col_indices if exog_cols else None,
                        rolling_mean_excl_col_indices=rolling_mean_excl_col_indices if exog_cols else None,
                        exog_scaler=exog_scaler if exog_cols else None,
                        exog_cols=exog_cols if exog_cols else None,
                        node_feature_mode=node_feature_mode,
                        initial_target_window=initial_target_window,
                        target_z_scaler=target_z_scaler,
                        rebuild_ctx=gcn_rebuild_ctx,
                        neighbour_log_out=_step_nbr_log,
                    )

                # Everything the results step needs, bound NOW: in joint mode the
                # rollout runs after this loop has moved on to other products.
                rec = dict(
                    product_id=product_id, store_id=store_id, seed=seed, metric=metric,
                    model_variant=model_variant, window_size=window_size,
                    step_size=step_size, param_val=param_val,
                    is_threshold_mode=is_threshold_mode,
                    current_threshold=current_threshold,
                    current_percentile=current_percentile, inf_threshold=inf_threshold,
                    enable_edges=enable_edges, enable_second_degree=enable_second_degree,
                    ablate_z=ablate_z, node_feature_mode=node_feature_mode,
                    test=test, train_losses=train_losses, val_losses=val_losses,
                    results=results_by_w_s[key], all_step_neighbours=_all_step_neighbours,
                    step_nbr_log=_step_nbr_log, resume_key=_resume_key,
                )
                if joint_grp is not None:
                    # Phase A: model trained, rollout left as an unstarted generator.
                    joint_grp['members'].append(dict(
                        product_id=product_id, steps=steps, scaler=scaler,
                        # raw units -> panel scale (z-score panel for distance metrics)
                        df_scaler=(product_scalers[product_id]
                                   if current_df_wide is df_wide_scaled else None),
                        first_forecast_col=first_forecast_col, rec=rec,
                    ))
                    print(f"[JOINT] {model_variant} trained for product {product_id}; "
                          f"rollout deferred until all {len(pool_items)} pool products are trained")
                else:
                    forecast = scaler.inverse_transform(
                        np.array(list(steps), dtype=np.float32).reshape(-1, 1)).flatten()
                    _finalize_result(rec, forecast)

            plot_job = dict(
                results_by_w_s=results_by_w_s, df_p=df_p, train=train, val=val, test=test,
                train_slice=train_slice, val_slice=val_slice, test_slice=test_slice,
                thresholds=thresholds, percentiles=percentiles,
                grid_search_plots_dir=grid_search_plots_dir, metric=metric,
                product_id=product_id, seed=seed,
                neighbour_series=_neighbour_series, all_step_neighbours=_all_step_neighbours,
            )
            if joint_mode:
                _deferred_plots.append(plot_job)      # forecasts arrive at _flush_joint
            else:
                _plot_config(plot_job)

        # ── Per-product timing ─────────────────────────────────────────────
        product_elapsed = time.time() - product_t0
        product_times.append((product_id, store_id, seed, product_elapsed))
        print(f"\n[TIMING] Product {product_id} | store {store_id} | exp {seed}: "
              f"{product_elapsed:.1f} s ({product_elapsed/60:.2f} min)")

        # ── Progress + ETA (this worker's shard) ───────────────────────────
        # ETA uses the average wall-clock per completed unit (which folds in
        # graph-build overhead), extrapolated over the units still remaining.
        units_done += 1
        units_left = total_units - units_done
        run_elapsed = time.time() - total_t0
        avg_per_unit = run_elapsed / units_done
        eta_seconds = avg_per_unit * units_left
        print(f"[PROGRESS] Worker {worker_id}/{num_workers}: "
              f"{units_done}/{total_units} done | {units_left} remaining "
              f"| elapsed {run_elapsed/60:.1f} min | avg {avg_per_unit/60:.2f} min/unit "
              f"| ETA {eta_seconds/60:.1f} min ({eta_seconds/3600:.2f} h)")

    # Phase B for the last seed (earlier seeds were flushed at each seed change).
    if _joint_groups:
        _flush_joint()

    # ── Total timing & persist ────────────────────────────────────────────────
    total_elapsed = time.time() - total_t0
    print("\n" + "=" * 80)
    print("TIMING SUMMARY")
    print("=" * 80)
    print(f"  TOTAL: {total_elapsed:.1f} s  ({total_elapsed/60:.2f} min)  "
          f"across {len(PRODUCTS_TO_TEST)} products")

    with open(timings_csv_path, "w", newline="") as fh:
        w = _csv_mod.writer(fh)
        w.writerow(["product_id", "store_id", "seed", "seconds"])
        for pid, sid, eidx, sec in product_times:
            w.writerow([pid, sid, eidx, f"{sec:.3f}"])
        w.writerow(["TOTAL_ALL", "", "", f"{total_elapsed:.3f}"])
    print(f"  Timings written to: {timings_csv_path}")



if __name__ == '__main__':
    main()
