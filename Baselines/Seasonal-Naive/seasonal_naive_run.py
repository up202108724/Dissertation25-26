"""
Seasonal-Naive baseline (Hyndman & Athanasopoulos, FPP3 §5.2).

Protocol
--------
* Forecast for day ``T + h`` (h = 1..H) is the value observed one season earlier,
  repeating the last observed season:  ``y_hat[T+h] = y[T + h - m * (floor((h-1)/m) + 1)]``.
* ``m = SEASON_LENGTH`` (7 = weekly seasonality for daily sales).
* The history ends at the last validation day, so the 153-day test forecast starts
  from exactly the same point as the other models (no test data is used).
* No training, no scaling, no exogenous features, no randomness.

Seeds: the method is deterministic, so every seed gives the same forecast.  One row
per seed is still written so the results CSV lines up row-for-row with the other
models (same seeds x products) for the statistical comparisons.

Data, splits, products, seeds and CSV columns come from ``Baselines/experiment_config.py``.

Run from anywhere:  python Baselines/Seasonal-Naive/seasonal_naive_run.py
"""

import importlib.util
import os
import sys
import time

import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
BASELINES_DIR = os.path.abspath(os.path.join(script_dir, '..'))
if BASELINES_DIR not in sys.path:
    sys.path.insert(0, BASELINES_DIR)

import experiment_config as cfg  # noqa: E402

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
SEASON_LENGTH = 7        # m: weekly seasonality
SAVE_PLOTS = True

MODEL_NAME = 'seasonal_naive'
RESULTS_CSV = os.path.join(script_dir, 'seasonal_naive_results.csv')


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
def seasonal_naive_forecast(history, horizon, m=SEASON_LENGTH):
    """Repeat the last ``m`` observations of ``history`` for ``horizon`` steps."""
    history = np.asarray(history, dtype=float)
    if len(history) < m:
        raise ValueError(f"history ({len(history)}) shorter than season length ({m})")
    last_season = history[-m:]
    return last_season[np.arange(horizon) % m]


# -----------------------------------------------------------------------------
# Main Loop
# -----------------------------------------------------------------------------
def main():
    print(f"Loading data from {cfg.DATA_PATH}...")
    df = cfg.load_data()
    products = cfg.get_products()
    print(f"Running {len(products)} (item_id, store_id) pairs x {len(cfg.SEEDS)} seeds.")
    plot_results = _load_plot_results() if SAVE_PLOTS else None

    results = []
    for item_id, store_id in products:
        df_product = cfg.product_frame(df, item_id, store_id)
        train_slice, val_slice, test_slice, _ = cfg.split_slices(len(df_product))

        series = df_product[cfg.TARGET_COL].values.astype(float)
        train, val, test = series[train_slice], series[val_slice], series[test_slice]

        # Sanity check on validation: forecast val from the end of train.
        val_mae = cfg.compute_metrics(val, seasonal_naive_forecast(train, len(val)))[1]

        # Test forecast from the end of validation (same origin as the other models).
        t0 = time.time()
        forecast = seasonal_naive_forecast(np.concatenate([train, val]), len(test))
        infer_time = time.time() - t0

        rmse, mae, bias, score, pocid = cfg.compute_metrics(test, forecast)
        print(f"--- {MODEL_NAME} | Item: {item_id}, Store: {store_id} --- "
              f"RMSE {rmse:.4f} | MAE {mae:.4f} | bias {bias:.4f} | POCID {pocid:.3f} "
              f"| val MAE {val_mae:.4f}")

        for seed in cfg.SEEDS:
            results.append(cfg.gnn_row(item_id, store_id, seed, MODEL_NAME,
                                       rmse, mae, bias, score, pocid,
                                       train_time=0.0, inference_time=infer_time, best_epoch=0))

        if plot_results is not None:
            plot_dir = os.path.join(script_dir, 'plots')
            os.makedirs(plot_dir, exist_ok=True)
            plot_results(
                train, val, test, {MODEL_NAME: forecast},
                df_product[cfg.DATE_COL][train_slice].values,
                df_product[cfg.DATE_COL][val_slice].values,
                df_product[cfg.DATE_COL][test_slice].values,
                {MODEL_NAME: []}, {MODEL_NAME: []}, target_col=cfg.TARGET_COL,
                title=f'{MODEL_NAME} (m={SEASON_LENGTH}) - Item {item_id} Store {store_id}',
                save_path=os.path.join(plot_dir, f'item{item_id}_store{store_id}.html'),
                rmse={MODEL_NAME: rmse}, mae={MODEL_NAME: mae}, bias={MODEL_NAME: bias},
                score={MODEL_NAME: score}, pocid={MODEL_NAME: pocid}, df_full=df_product)

    cfg.save_results(results, RESULTS_CSV)
    print(f"Experiments completed. Results saved to {RESULTS_CSV}.")


if __name__ == "__main__":
    main()
