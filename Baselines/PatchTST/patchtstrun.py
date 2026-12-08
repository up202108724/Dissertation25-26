"""
PatchTST trained and evaluated with its own protocol (Nie et al., ICLR 2023,
``yuqinie98/PatchTST`` ``PatchTST_supervised/exp/exp_main.py``).

Protocol
--------
* Direct multi-step forecasting: one forward pass maps the last ``SEQ_LEN``
  days to all ``forecast_horizon`` days.  No recursion, no fed-back predictions.
* Univariate (``features='S'``): the target series only, no exogenous features.
  RevIN inside the model handles per-window normalisation.
* ``StandardScaler`` fitted on the train split only.
* Windows ``(seq_len -> pred_len)`` sliding by one day.  The 153-day horizon is
  longer than the 61-day validation split, so validation windows end inside
  train+val and their loss counts only the validation days they reach
  (``experiment_config.DirectWindowDataset(eval_from=train_size)``).
* Adam + MSE, ``OneCycleLR`` (stepped every batch, ``pct_start=0.3``), early
  stopping on the validation loss; the best-validation checkpoint is restored.
* Test: the last ``SEQ_LEN`` days before the test period -> one 153-day forecast.

Deviation: training windows are not shuffled (time-series ordering is kept).

Data, splits, products, seeds and CSV columns come from ``Baselines/experiment_config.py``.

Run from anywhere:  python Baselines/PatchTST/patchtstrun.py
"""

import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

script_dir = os.path.dirname(os.path.abspath(__file__))
BASELINES_DIR = os.path.abspath(os.path.join(script_dir, '..'))
for _p in (script_dir, BASELINES_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from patchtst import PatchTST  # noqa: E402
import experiment_config as cfg  # noqa: E402
from experiment_config import DirectWindowDataset, masked_mse  # noqa: E402

REPO_DIR = cfg.REPO_DIR


def _load_plot_results():
    """plot_results from GNN/plots.py, loaded by file path.  None if unavailable."""
    path = os.path.join(REPO_DIR, 'GNN', 'plots.py')
    try:
        spec = importlib.util.spec_from_file_location('baseline_plots', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.plot_results
    except Exception as exc:                       # missing file or plotly
        print(f"[plots disabled] {exc}")
        return None


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_PATH = cfg.DATA_PATH
DATE_COL = cfg.DATE_COL
TARGET_COL = cfg.TARGET_COL

# Splits / products / seeds shared with the GNN runner (experiment_config.py).
train_size = cfg.TRAIN_SIZE
val_size = cfg.VAL_SIZE
forecast_horizon = cfg.FORECAST_HORIZON   # pred_len
SEQ_LEN = 30             # seq_len (lookback)

# PatchTST.  The paper uses patch 16 / stride 8 on a 336-day lookback (~41 patches,
# a patch is ~5% of the window).  Applied to a 30-day lookback that would give a
# patch of over half the window and only 3 patches, so attention would have
# almost nothing to mix.  Patch 8 / stride 4 keeps 7 patches (50% overlap, as in
# the paper), and matches the GNN PatchTST runs and the PatchTST defaults.
PATCH_LEN = 8
STRIDE = 4
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
D_FF = 64
DROPOUT = 0.2
REVIN = True

# Training hyper-parameters (paper defaults).
batch_size = 32
EPOCHS = 100             # train_epochs
PATIENCE = 10
LEARNING_RATE = 0.0001   # OneCycleLR max lr
PCT_START = 0.3

seeds = cfg.SEEDS
SAVE_PLOTS = True

MODEL_NAME = 'patchtst'
RESULTS_CSV = os.path.join(script_dir, 'patchtst_results.csv')


def reseed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


metrics = cfg.compute_metrics


# -----------------------------------------------------------------------------
# Training (exp_main.Exp_Main.train / vali)
# -----------------------------------------------------------------------------
def evaluate(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y, mask in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            total += masked_mse(model(x), y, mask).item() * len(x)
            n += len(x)
    return total / max(n, 1)


def train_patchtst(model, train_loader, val_loader, device, model_path):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=PCT_START)
    best_val, best_epoch, wait = float('inf'), 0, 0
    train_losses, val_losses = [], []
    t0 = time.time()

    for epoch in range(EPOCHS):
        model.train()
        total, n = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(x)
            n += len(x)
        train_loss = total / max(n, 1)
        val_loss = evaluate(model, val_loader, criterion, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:3d}/{EPOCHS} | train {train_loss:.6f} | val {val_loss:.6f} "
                  f"| lr {optimizer.param_groups[0]['lr']:.2e}")

        if val_loss < best_val:
            best_val, best_epoch, wait = val_loss, epoch + 1, 0
            torch.save(model.state_dict(), model_path)
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(torch.load(model_path, map_location=device))
    return model, train_losses, val_losses, best_epoch, time.time() - t0


# -----------------------------------------------------------------------------
# Main Loop
# -----------------------------------------------------------------------------
def main():
    print(f"Loading data from {DATA_PATH}...")
    df = cfg.load_data()
    products = cfg.get_products()
    print(f"Running {len(products)} (item_id, store_id) pairs x {len(seeds)} seeds.")
    plot_results = _load_plot_results() if SAVE_PLOTS else None

    results = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for seed in seeds:
        for item_id, store_id in products:
            print(f"\n--- {MODEL_NAME} | Seed: {seed}, Item: {item_id}, Store: {store_id} ---")
            df_product = cfg.product_frame(df, item_id, store_id)
            train_slice, val_slice, test_slice, _ = cfg.split_slices(len(df_product))

            series = df_product[TARGET_COL].values.astype(float)
            train, val, test = series[train_slice], series[val_slice], series[test_slice]

            scaler = StandardScaler()
            scaler.fit(train.reshape(-1, 1))
            train_val_scaled = scaler.transform(np.concatenate([train, val]).reshape(-1, 1)).ravel()

            train_ds = DirectWindowDataset(train_val_scaled[:train_size], SEQ_LEN, forecast_horizon)
            val_ds = DirectWindowDataset(train_val_scaled, SEQ_LEN, forecast_horizon, eval_from=train_size)
            if len(train_ds) == 0 or len(val_ds) == 0:
                raise ValueError(f"no windows: train={len(train_ds)} val={len(val_ds)} "
                                 f"(seq_len={SEQ_LEN}, pred_len={forecast_horizon})")
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
            print(f"windows: train={len(train_ds)} val={len(val_ds)}")

            reseed(seed)
            model = PatchTST(
                SEQ_LEN, horizon=forecast_horizon, patch_len=PATCH_LEN, stride=STRIDE,
                d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS, d_ff=D_FF,
                dropout=DROPOUT, revin=REVIN).to(device)

            model_dir = os.path.join(script_dir, 'best_models', f'seed_{seed}')
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, f'patchtst_item{item_id}_store{store_id}.pth')
            model, t_losses, v_losses, best_epoch, train_time = train_patchtst(
                model, train_loader, val_loader, device, model_path)

            # Direct forecast of the whole test period from the last SEQ_LEN known days.
            model.eval()
            t0 = time.time()
            with torch.no_grad():
                x = torch.tensor(train_val_scaled[-SEQ_LEN:], dtype=torch.float32, device=device)
                pred_scaled = model(x.view(1, SEQ_LEN, 1)).cpu().numpy().reshape(-1, 1)
            infer_time = time.time() - t0
            forecast = scaler.inverse_transform(pred_scaled).ravel()

            rmse, mae, bias, score, pocid = metrics(test, forecast)
            print(f"RMSE {rmse:.4f} | MAE {mae:.4f} | bias {bias:.4f} | POCID {pocid:.3f}")

            results.append(cfg.gnn_row(
                item_id, store_id, seed, MODEL_NAME, rmse, mae, bias, score, pocid,
                train_time=train_time, inference_time=infer_time, best_epoch=best_epoch))
            # Save after every model so an interrupted run keeps its results.
            cfg.save_results(results, RESULTS_CSV)

            if plot_results is not None:
                plot_dir = os.path.join(script_dir, 'plots', f'seed_{seed}')
                os.makedirs(plot_dir, exist_ok=True)
                plot_results(
                    train, val, test, {MODEL_NAME: forecast},
                    df_product[DATE_COL][train_slice].values,
                    df_product[DATE_COL][val_slice].values,
                    df_product[DATE_COL][test_slice].values,
                    {MODEL_NAME: t_losses}, {MODEL_NAME: v_losses}, target_col=TARGET_COL,
                    title=f'{MODEL_NAME} - Item {item_id} Store {store_id} (Seed {seed})',
                    save_path=os.path.join(plot_dir, f'item{item_id}_store{store_id}.html'),
                    rmse={MODEL_NAME: rmse}, mae={MODEL_NAME: mae}, bias={MODEL_NAME: bias},
                    score={MODEL_NAME: score}, pocid={MODEL_NAME: pocid}, df_full=df_product)

    print(f"Experiments completed. Results saved to {RESULTS_CSV}.")


if __name__ == "__main__":
    main()
