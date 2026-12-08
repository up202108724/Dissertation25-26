import sys
import os
import time
import csv
import glob as _glob_mod
import subprocess
import threading
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..')))  # repo root
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, '..')))        # Baselines/
import experiment_config as cfg

from model_utils.plots import plot_results
from Baselines.MLP.utils import generate_exogenous_features, ExogenousScaler
from Baselines.MLP.train import TrainConfig, train_mlp_forecaster
from Baselines.MLP.inference import recursive_inference_dynamic_exog
# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# ── Data, splits, products, seeds: shared with the GNN runner (experiment_config.py)
DATA_PATH = cfg.DATA_PATH
TOP_DATA_PATH = cfg.TOP_DATA_PATH
DATE_COL = cfg.DATE_COL
TARGET_COL = cfg.TARGET_COL

val_size = cfg.VAL_SIZE
forecast_horizon = cfg.FORECAST_HORIZON
train_size = cfg.TRAIN_SIZE
lookback_window = cfg.LOOKBACK_WINDOW
EXOG_COLS = [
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

batch_size = 32
hidden_sizes = (128, 64)
dropout = 0.2
EPOCHS = 1000
LEARNING_RATE = 0.001
seeds = cfg.SEEDS

loss_type = 'MSELoss'

RESULTS_CSV_NAME = 'mlp_strategies_results.csv'
MODEL_NAME = 'mlp_baseline'

# None -> the GNN runner's product list (all pairs in TOP_DATA_PATH, sorted).
# Override with a list of (item_id, store_id) tuples to run only a subset.
PRODUCTS_TO_TEST = cfg.PRODUCTS_TO_TEST

# ── Parallelism config ──────────────────────────────────────────────────
# PARALLEL_MODE: "product" → one subprocess per product-shard (recommended)
#                "seed"    → one subprocess per seed (each handles all products)
# MAX_CONCURRENT caps simultaneous processes (Ryzen 7 5600X: 6 physical cores).
# N_PRODUCT_WORKERS: how many product shards to create (product mode only).
# PRODUCTS_END: only distribute products[:PRODUCTS_END]; None = all.
# NO_MERGE=True skips merging the per-worker CSVs into the canonical CSV.
PARALLEL = True
PARALLEL_MODE = "product"   # "seed" or "product"
MAX_CONCURRENT = 6
N_PRODUCT_WORKERS = 6       # product mode: products / N_PRODUCT_WORKERS each
PRODUCTS_END = cfg.PRODUCTS_END   # 60, as in the GNN runner
NO_MERGE = False


# ─────────────────────────────────────────────────────────────────────────
# Parallel launchers (one subprocess per product-shard or per seed)
# ─────────────────────────────────────────────────────────────────────────
def _merge_worker_csvs(suffix=''):
    """
    Merge per-worker ``mlp_strategies_results_w*{suffix}.csv`` files into the
    canonical CSV.  ``suffix='_extra'`` merges the timing sidecars instead.
    """
    partial_files = sorted(
        f for f in _glob_mod.glob(
            os.path.join(SCRIPT_DIR, RESULTS_CSV_NAME.replace('.csv', f'_w*{suffix}.csv')))
        if suffix or not f.endswith('_extra.csv')
    )
    if not partial_files:
        return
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
                        row.get("seed", ""), row.get("model_variant", ""),
                    )
                    if key not in seen:
                        seen.add(key)
                        rows.append(row)
        except Exception as e:
            print(f"  Warning: could not read {p}: {e}")
    if header is None:
        return
    out_path = os.path.join(SCRIPT_DIR, RESULTS_CSV_NAME.replace('.csv', f'{suffix}.csv'))
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Merged {len(rows)} rows from {len(partial_files)} files -> {out_path}")


def _spawn_workers(jobs, max_concurrent, no_merge=False):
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
                "MLP_WORKER_ID": str(wid),
                "MLP_NUM_WORKERS": str(nw),
                # 1 thread each so the processes share cores cleanly instead of
                # all fighting for every core.
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                **extra_env,
            }
            cmd = [sys.executable, __file__]
            log_path = os.path.join(SCRIPT_DIR, log_name)
            print(f"[START] worker={wid}/{nw}  log={log_name}", flush=True)
            t0 = time.time()
            with open(log_path, "w") as log_fh:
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
        print(f"\nMerging partial CSVs -> {RESULTS_CSV_NAME}")
        _merge_worker_csvs()
        _merge_worker_csvs('_extra')


def _run_parallel_products(num_workers, max_concurrent, no_merge=False):
    """One subprocess per disjoint product slice; each runs all seeds for its shard."""
    jobs = [
        (wid, num_workers, {}, f"log_worker{wid}_of{num_workers}.txt")
        for wid in range(num_workers)
    ]
    _spawn_workers(jobs, max_concurrent, no_merge=no_merge)


def _run_parallel_seeds(seed_list, max_concurrent, no_merge=False):
    """One subprocess per seed; each handles all products for that single seed."""
    jobs = [
        (wid, 1, {"MLP_SEED": str(seed)}, f"log_seed{seed}.txt")
        for wid, seed in enumerate(seed_list)
    ]
    _spawn_workers(jobs, max_concurrent, no_merge=no_merge)


# -----------------------------------------------------------------------------
# Main Loop
# -----------------------------------------------------------------------------
def main():
    worker_id   = int(os.environ.get("MLP_WORKER_ID", "0"))
    num_workers = int(os.environ.get("MLP_NUM_WORKERS", "1"))

    # Limit PyTorch's intra-op thread pool to 1 when running as a product-shard
    # worker so the processes share the cores instead of all claiming them.
    if num_workers > 1:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    # ── Parallel launcher (coordinator only) ────────────────────────────
    # Workers are identified by MLP_NUM_WORKERS > 1 (product mode) or by
    # MLP_SEED being set (seed mode).  The bare coordinator has neither.
    is_worker = num_workers > 1 or "MLP_SEED" in os.environ
    if PARALLEL and not is_worker:
        if PARALLEL_MODE == "seed":
            _run_parallel_seeds(
                seed_list=seeds, max_concurrent=MAX_CONCURRENT, no_merge=NO_MERGE,
            )
        else:  # "product"
            _run_parallel_products(
                num_workers=N_PRODUCT_WORKERS, max_concurrent=MAX_CONCURRENT,
                no_merge=NO_MERGE,
            )
        return

    # Seed-mode workers run a single seed; product-mode workers run all seeds.
    seeds_to_run = ([int(os.environ["MLP_SEED"])] if "MLP_SEED" in os.environ
                    else list(seeds))

    print(f"Loading data from {DATA_PATH}...")
    df = cfg.load_data()
    df = generate_exogenous_features(df, date_col=DATE_COL, exog_cols=EXOG_COLS)
    
    # Same (item_id, store_id) list as the GNN runner: TOP_DATA_PATH pairs, sorted,
    # cut to PRODUCTS_END.  Override via PRODUCTS_TO_TEST.
    products = cfg.get_products(PRODUCTS_TO_TEST, PRODUCTS_END)
    print(f"Running {len(products)} (item_id, store_id) pairs.")

    # ── Product sharding (parallelism across workers) ────────────────────
    # Each worker processes a disjoint slice so multiple processes run
    # simultaneously without duplicating work.  In seed mode (num_workers==1)
    # this is a no-op and every worker handles all products for its seed.
    n_products_total = len(products)
    products = products[worker_id::num_workers]
    print(f"Worker {worker_id}/{num_workers}: processing "
          f"{len(products)} / {n_products_total} products  |  seeds={seeds_to_run}")

    results = []

    # ── Per-worker CSV (avoids concurrent-write races) ───────────────────
    # Each worker appends rows to its own *_w{id}.csv; the coordinator merges
    # them into the canonical CSV after all workers finish.
    worker_csv_suffix = f"_w{worker_id}" if num_workers > 1 else ""
    RESULTS_CSV = os.path.join(
        SCRIPT_DIR, RESULTS_CSV_NAME.replace('.csv', f'{worker_csv_suffix}.csv')
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for seed in seeds_to_run:
        for item_id, store_id in products:
            print(f"\n--- Seed: {seed}, Item: {item_id}, Store: {store_id} ---")
            df_product = cfg.product_frame(df, item_id, store_id)
            train_slice, val_slice, test_slice, _ = cfg.split_slices(len(df_product))

            train = df_product[TARGET_COL][train_slice].values
            val = df_product[TARGET_COL][val_slice].values
            test = df_product[TARGET_COL][test_slice].values

            scaler = MinMaxScaler()
            scaler.fit(train.reshape(-1, 1))

            # Type-aware exog scaler (pass-through for binary/cyclical, MinMax for
            # continuous), fit on train only. df_product stays unscaled: train and
            # inference apply it themselves.
            exog_scaler = ExogenousScaler(continuous_strategy='minmax')
            exog_scaler.fit(df_product[EXOG_COLS].iloc[train_slice], EXOG_COLS)

            model_path = os.path.join(
                SCRIPT_DIR, 'best_models', f'seed_{seed}', loss_type,
                f'mlp_item{item_id}_store{store_id}.pth',
            )
            os.makedirs(os.path.dirname(model_path), exist_ok=True)

            train_cfg = TrainConfig(
                lookback=lookback_window,
                horizon=1,
                batch_size=batch_size,
                train_size=train_size,
                val_size=val_size,
                lr=LEARNING_RATE,
                epochs=EPOCHS,
                hidden_sizes=hidden_sizes,
                dropout=dropout,
                device=str(device),
            )

            # Returns the model with the best-validation weights already loaded.
            start_train = time.time()
            model, _, t_losses, v_losses, best_epoch = train_mlp_forecaster(
                df=df_product, cfg=train_cfg, seed=seed, loss_type='mse',
                product_id=f"{item_id}_{store_id}", scaler=scaler, target_channel=0,
                target_col=TARGET_COL, exog_cols=EXOG_COLS, test_size=forecast_horizon,
                exog_scaler=exog_scaler, best_model_path=model_path,
            )
            train_time = time.time() - start_train

            # Leak-safe recursive inference: lag/rolling cols are recomputed from
            # the running prediction buffer, never from ground-truth test.
            start_infer = time.time()
            forecast = recursive_inference_dynamic_exog(
                model=model,
                target_scaler=scaler,
                exog_scaler=exog_scaler,
                exog_cols=EXOG_COLS,
                history_target_unscaled=np.concatenate([train, val]).astype(np.float32),
                history_exog_unscaled=df_product[EXOG_COLS].iloc[val_slice].iloc[-lookback_window:].reset_index(drop=True),
                future_exog_unscaled=df_product[EXOG_COLS].iloc[test_slice].reset_index(drop=True),
                target_channel=0,
                device=str(device),
            )
            forecast = np.asarray(forecast, dtype=float)
            infer_time = time.time() - start_infer

            rmse, mae, bias, score, pocid = cfg.compute_metrics(test, forecast)
            print(f"RMSE {rmse:.4f} | MAE {mae:.4f} | bias {bias:.4f} | POCID {pocid:.3f}")

            row = cfg.gnn_row(item_id, store_id, seed, MODEL_NAME,
                              rmse, mae, bias, score, pocid,
                              train_time=train_time, inference_time=infer_time,
                              best_epoch=best_epoch)
            results.append(row)
            # Append incrementally so a crashed worker keeps finished rows.
            cfg.save_results([row], RESULTS_CSV, append=True)

            # --- Plot forecast ---
            plot_dir = os.path.join(SCRIPT_DIR, f'grid_search_plots/seed_{seed}/{loss_type}')
            os.makedirs(plot_dir, exist_ok=True)
            plot_path = os.path.join(plot_dir, f'item{item_id}_store{store_id}.html')

            plot_results(train, val, test, {'MLP': forecast},
                         df_product[DATE_COL][train_slice].values,
                         df_product[DATE_COL][val_slice].values,
                         df_product[DATE_COL][test_slice].values,
                         {'MLP': t_losses}, {'MLP': v_losses},
                         target_col=TARGET_COL, title=f'MLP - Item {item_id} Store {store_id} (Seed {seed})',
                         save_path=plot_path,
                         rmse={'MLP': rmse}, mae={'MLP': mae}, bias={'MLP': bias},
                         score={'MLP': score}, pocid={'MLP': pocid}, df_full=df_product)

    print(f"Worker {worker_id}/{num_workers}: experiments completed. "
          f"Wrote {len(results)} rows to {RESULTS_CSV}.")

if __name__ == "__main__":
    main()
