import sys
import os
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import random
from sklearn.preprocessing import MinMaxScaler

# Imports resolve from any working directory.
script_dir = os.path.dirname(os.path.abspath(__file__))
BASELINES_DIR = os.path.abspath(os.path.join(script_dir, '..'))
REPO_DIR = os.path.abspath(os.path.join(script_dir, '..', '..'))
for _p in (script_dir, BASELINES_DIR, REPO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_utils.plots import plot_results
from model_utils.utils import generate_exogenous_features
from lstm import LSTM
from dataset import TimeSeriesDataset
from lstm_train import train_model
from lstm_inference import recursive_inference
import experiment_config as cfg
# -----------------------------------------------------------------------------
# Configuration  (data, splits, products, seeds: Baselines/experiment_config.py)
# -----------------------------------------------------------------------------
DATA_PATH = cfg.DATA_PATH
DATE_COL = cfg.DATE_COL
TARGET_COL = cfg.TARGET_COL

train_size = cfg.TRAIN_SIZE
val_size = cfg.VAL_SIZE
forecast_horizon = cfg.FORECAST_HORIZON
lookback_window = cfg.LOOKBACK_WINDOW   # >= max lag (lag_30): the recursive rollout rebuilds lags from this window

EXOG_COLS = [
    "day_of_week", "day_of_month", "week_of_year", "week_of_month",
    "month", "quarter", "is_weekend",
    "lag_1", "lag_7",  "lag_30",
    #"rolling_mean_excl_7", "rolling_mean_excl_3", "rolling_mean_excl_5","rolling_mean_excl_15",
    "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end",
    "is_monday", "is_friday",
    "is_holiday", "is_thanksgiving", "is_black_friday",
    "is_christmas", "is_christmas_eve", "is_new_year_eve",
    "is_pre_holiday_1", "is_pre_holiday_2", "is_pre_holiday_3", "is_pre_holiday_7",
    "is_post_holiday_1", "is_post_holiday_2", "is_post_holiday_3", "is_post_holiday_7",
    "is_bridge_day",
]

batch_size = 32
hidden_size = 32
num_layers = 1
dropout = 0.0
EPOCHS = 1000
LEARNING_RATE = 0.001
seeds = cfg.SEEDS

loss_type = 'MSELoss'

MODEL_NAME = 'lstm_baseline'
RESULTS_CSV = os.path.join(script_dir, 'lstm_results.csv')


def reseed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# -----------------------------------------------------------------------------
# Main Loop
# -----------------------------------------------------------------------------
def main():
    print(f"Loading data from {DATA_PATH}...")
    df = cfg.load_data()
    df = generate_exogenous_features(df, date_col=DATE_COL, target_col=TARGET_COL,
                                     exog_cols=EXOG_COLS)

    products = cfg.get_products()
    print(f"Running {len(products)} (item_id, store_id) pairs x {len(seeds)} seeds.")
    results = []
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = nn.MSELoss()
    criterion2 = nn.MSELoss()

    for seed in seeds:
        for item_id, store_id in products:
            df_product = cfg.product_frame(df, item_id, store_id)
            train_slice, val_slice, test_slice, test_start_idx = cfg.split_slices(len(df_product))
            
            train = df_product[TARGET_COL][train_slice].values
            val = df_product[TARGET_COL][val_slice].values
            test = df_product[TARGET_COL][test_slice].values
            
            scaler = MinMaxScaler()
            train_scaled = scaler.fit_transform(train.reshape(-1, 1)).flatten()
            val_scaled = scaler.transform(val.reshape(-1, 1)).flatten()

            exog_train = df_product[EXOG_COLS][train_slice].values
            exog_val = df_product[EXOG_COLS][val_slice].values
            exog_test = df_product[EXOG_COLS][test_slice].values
            
            exog_scaler = MinMaxScaler()
            exog_train_scaled = exog_scaler.fit_transform(exog_train)
            exog_val_scaled = exog_scaler.transform(exog_val)
            exog_test_scaled = exog_scaler.transform(exog_test)
            
            input_size = 1 + len(EXOG_COLS)
            
            train_dataset = TimeSeriesDataset(train_scaled, exog_train_scaled, lookback_window)
            val_dataset = TimeSeriesDataset(val_scaled, exog_val_scaled, lookback_window)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
            val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
            
            train_index = df_product[DATE_COL][train_slice].values
            val_index = df_product[DATE_COL][val_slice].values
            test_index = df_product[DATE_COL][test_slice].values

            print(f"\n--- LSTM | Seed: {seed}, Item: {item_id}, Store: {store_id} ---")
            reseed(seed)
            model = LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=150//3)

            model_dir = os.path.join(script_dir, 'best_models', f'seed_{seed}', loss_type)
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, f'lstm_item{item_id}_store{store_id}.pth')

            # Train with early stopping on the validation loss; best-validation weights are saved.
            model, t_losses, v_losses, best_epoch, train_time = train_model(
                EPOCHS, model, train_loader, val_loader, EXOG_COLS,
                criterion, criterion2, optimizer, device, model_path, scheduler, 150)

            # Load best model
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path))

            # Inference
            forecast, infer_time = recursive_inference(
                model, test_start_idx, lookback_window, val_scaled, exog_val_scaled, exog_test_scaled, exog_test,
                scaler, exog_scaler, df_product, device, EXOG_COLS, forecast_horizon, item_id, store_id, loss_type, script_dir
            )

            forecast = np.asarray(forecast, dtype=float)
            rmse, mae, bias, score, pocid = cfg.compute_metrics(test, forecast)
            print(f"RMSE {rmse:.4f} | MAE {mae:.4f} | bias {bias:.4f} | POCID {pocid:.3f}")

            results.append(cfg.gnn_row(
                item_id, store_id, seed, MODEL_NAME, rmse, mae, bias, score, pocid,
                train_time=train_time, inference_time=infer_time, best_epoch=best_epoch))
            # Save after every model so an interrupted run keeps its results.
            cfg.save_results(results, RESULTS_CSV)

            # --- Plot Forecast ---
            plot_dir = os.path.join(script_dir, f'grid_search_plots/seed_{seed}/{loss_type}')
            os.makedirs(plot_dir, exist_ok=True)
            plot_path = os.path.join(plot_dir, f'item{item_id}_store{store_id}.html')

            plot_results(train, val, test, {'LSTM': forecast},
                         train_index, val_index, test_index,
                         {'LSTM': t_losses}, {'LSTM': v_losses},
                         target_col=TARGET_COL, title=f'LSTM - Item {item_id} Store {store_id} (Seed {seed})',
                         save_path=plot_path,
                         rmse={'LSTM': rmse}, mae={'LSTM': mae}, bias={'LSTM': bias},
                         score={'LSTM': score}, pocid={'LSTM': pocid}, df_full=df_product)

    print(f"Experiments completed. Results saved to {RESULTS_CSV}.")

if __name__ == "__main__":
    main()
