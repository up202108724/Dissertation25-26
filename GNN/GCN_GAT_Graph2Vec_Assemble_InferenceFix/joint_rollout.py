"""
Joint recursive rollout: neighbour futures are PREDICTED, not observed.

The per-product rollouts (``iter_gcn_lstm_perstep``, ``iter_gcn_mlp_perstep``,
``iter_graph2vec_perstep``) read every neighbour's demand from the ``df_wide``
panel they are given.  In the default ("observed") setting that panel holds the
real test-period demand of the neighbours (nowcasting assumption).

Here every product in the neighbour pool is forecast by its own trained model
and the panel is filled with those forecasts as the rollout advances, as a
global model would do:

    panel[:, d0:] = NaN                      # no test-period value is known
    for step s = 0 .. H-1:
        for every product p:                 # each one reads panel[:, < d0+s]
            ŷ_p(d0+s) = next(rollout_p)      #   predicts day d0+s, then builds its
                                             #   graph for day d0+s from [d0+s-W, d0+s-1]
        panel[p, d0+s] = ŷ_p(d0+s)  for all p     # written only after every product

Writing a step's predictions only after every product has taken that step makes
the result independent of the order the products are visited in.  A product's
step-s graph reads columns up to ``d0+s-1``, all already filled with
predictions, so no observed test value is ever read.  The NaN fill is a guard:
a product that is not rolled out never looks like a neighbour (NaN windows fail
every threshold test), instead of leaking its observed future.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def make_prediction_panel(df_wide: pd.DataFrame, first_forecast_col: int) -> pd.DataFrame:
    """Copy of ``df_wide`` with every column from ``first_forecast_col`` on set to NaN."""
    panel = df_wide.copy()
    panel.iloc[:, int(first_forecast_col):] = np.nan
    return panel


def joint_recursive_rollout(members: List[dict], panel: pd.DataFrame,
                            horizon: int) -> Dict[object, np.ndarray]:
    """Step every member's rollout in lockstep, feeding predictions into ``panel``.

    members : list of dicts with
        product_id         row label of the product in ``panel``
        steps              generator from an ``iter_*_perstep`` function whose
                           ``df_wide`` / ``rebuild_ctx['df_wide']`` IS ``panel``;
                           yields one target-scaled prediction per step
        scaler             the product's target scaler (inverse -> raw units)
        df_scaler          scaler mapping raw units into ``panel`` scale
                           (per-product StandardScaler for distance metrics,
                           None for similarity metrics = raw)
        first_forecast_col panel column of the product's first forecast day
    panel   : the shared prediction panel (modified in place).
    horizon : number of recursive steps.

    Returns ``{product_id: forecast in raw units, shape (horizon,)}``.
    """
    ids = [m['product_id'] for m in members]
    if len(set(ids)) != len(ids):
        raise ValueError("each product may appear only once in a joint rollout")
    rows = {pid: panel.index.get_loc(pid) for pid in ids}
    scaled = {pid: [] for pid in ids}

    for step in range(horizon):
        writes = []
        for m in members:
            pid = m['product_id']
            y_scaled = float(next(m['steps']))
            scaled[pid].append(y_scaled)
            y_raw = float(m['scaler'].inverse_transform(
                np.array([[y_scaled]], dtype=np.float32))[0, 0])
            y_panel = (y_raw if m.get('df_scaler') is None else float(
                m['df_scaler'].transform(np.array([[y_raw]], dtype=np.float32))[0, 0]))
            writes.append((rows[pid], int(m['first_forecast_col']) + step, y_panel))
        for r, c, v in writes:
            if c < panel.shape[1]:
                panel.iat[r, c] = v

    for m in members:                      # every rollout must stop after `horizon` steps
        if next(m['steps'], None) is not None:
            raise RuntimeError(f"rollout of {m['product_id']} yielded more than {horizon} steps")

    # Same inverse transform as the single-product wrappers (whole float32 array).
    return {
        m['product_id']: m['scaler'].inverse_transform(
            np.asarray(scaled[m['product_id']], dtype=np.float32).reshape(-1, 1)).flatten()
        for m in members
    }
