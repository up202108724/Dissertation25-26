"""
Reviewer baselines: static-graph helpers.

Used by the ``static_*`` variants of
``GNN/GCN_GAT_Graph2Vec_Assemble_InferenceFix/graph2vec_gcn_gat_assmble_parallelized_workers.py``
(``static_gcn_lstm``, ``static_gat_mlp``, ``static_gat_dlinear``, ...).

The question these variants answer is: *is rebuilding the similarity graph every
day necessary?*  Instead of one ego-graph per sliding window, they use a single
consensus ego-graph built from the training-period windows only, and reuse it
for every day of train / val / test.  Node features still roll daily (the
runner rebuilds them from each day's window through the same ``nx_to_pyg``
converter), so only the topology and the edge weights are frozen.

Contract with the runner / inference code
-----------------------------------------
* ``training_window_range(train_start_col, train_end_col, W, step)`` returns
  ``(w0, w1)``: the half-open range of window indices ``[w0, w1)`` of the
  ``neighbourhood_graph`` list whose windows lie entirely inside
  ``[train_start_col, train_end_col)`` of the global wide matrix.
* ``build_static_consensus_graph(nx_graphs, target_id, w0, w1, top_k)`` returns
  a ``networkx.Graph`` that
    - contains ``target_id`` plus its selected direct neighbours,
    - carries an edge attribute ``weight`` (bigger == more similar, the same
      convention as ``utils.edge_weight_from_metric``),
    - carries ``G.graph['persistence']``: the fraction of training windows in
      which each selected neighbour appeared, in neighbour order,
  so it can be fed to ``build_pyg_graphs_from_nx_windows`` (train / val) and to
  ``inference_strategies._rebuild_step_graph`` via ``ctx['static_graph']``
  (test) without any change to those functions.

Only numpy and networkx are imported, so this module can be imported from any
of the runners regardless of which ``utils`` module is first on ``sys.path``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional, Sequence, Tuple

import numpy as np
import networkx as nx


# ──────────────────────────────────────────────────────────────────────────
# Training-window range
# ──────────────────────────────────────────────────────────────────────────
def training_window_range(
    train_start_col: int,
    train_end_col: int,
    window_size: int,
    step_size: int = 1,
) -> Tuple[int, int]:
    """Indices ``[w0, w1)`` of the sliding windows fully inside the training period.

    ``neighbourhood_graph`` produces window ``i`` over global columns
    ``[i*step, i*step + W)``.  A window is a training window when
    ``i*step >= train_start_col`` and ``i*step + W <= train_end_col``, i.e. it
    never touches a validation or test day.

    Parameters
    ----------
    train_start_col : first global column of the product's training period
                      (``product_offset + train_start_idx`` in the runner).
    train_end_col   : first global column AFTER the training period
                      (``product_offset + val_start_idx``), exclusive.
    window_size     : W, width of each graph window.
    step_size       : stride between consecutive windows.

    Returns
    -------
    (w0, w1) with ``w1`` exclusive, so ``nx_graphs[w0:w1]`` are the training
    windows.  Raises ``ValueError`` if no window fits.
    """
    if step_size < 1:
        raise ValueError(f"step_size must be >= 1, got {step_size}")
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    train_start_col = max(0, int(train_start_col))
    w0 = -(-train_start_col // step_size)                  # ceil division
    last_start = int(train_end_col) - window_size          # latest allowed start column
    if last_start < 0:
        raise ValueError(
            f"training period [{train_start_col}, {train_end_col}) is shorter "
            f"than the graph window ({window_size})"
        )
    w1 = last_start // step_size + 1                       # exclusive
    if w1 <= w0:
        raise ValueError(
            f"no window of size {window_size} (step {step_size}) fits entirely "
            f"inside the training period [{train_start_col}, {train_end_col})"
        )
    return w0, w1


# ──────────────────────────────────────────────────────────────────────────
# Static consensus ego-graph
# ──────────────────────────────────────────────────────────────────────────
def _canon(u, v):
    """Order-independent key for an undirected edge."""
    return (u, v) if repr(u) <= repr(v) else (v, u)


def build_static_consensus_graph(
    nx_graphs: Sequence[nx.Graph],
    target_id,
    w0: int,
    w1: int,
    top_k: Optional[int] = None,
    within_star_min_cooccurrence: float = 0.5,
) -> nx.Graph:
    """One ego-graph summarising the target's training-period neighbourhoods.

    Neighbour selection
        Each direct neighbour of ``target_id`` is scored by its *persistence*:
        the fraction of the training windows ``nx_graphs[w0:w1]`` in which it
        is linked to the target.  The ``k`` most persistent ones are kept
        (ties broken by mean edge weight, then by id, so the result is
        deterministic).

    Size ``k``
        ``top_k`` when given; otherwise the graph is density-matched to the
        dynamic variant: ``k = round(mean number of target neighbours per
        training window)``, with a floor of 1 when the target ever had a
        neighbour.  A fixed persistence cut-off is not used because
        neighbourhoods turn over very fast (most neighbours appear in only a
        small fraction of windows), so any fixed cut-off yields either an
        empty graph or a very different density from the dynamic one.

    Edge weights
        Target–neighbour weight = mean of that edge's ``weight`` over the
        windows where it was present (so weight measures similarity, and
        persistence separately measures stability).

    Edges between neighbours
        Copied only if the dynamic graphs had them (``enable_edges_within_star``)
        and the edge was present in at least ``within_star_min_cooccurrence`` of
        the training windows where both endpoints were neighbours of the target.
        Weight = mean over the windows where it was present.  Second-degree
        nodes are ignored: the PyG converters keep only the target's direct
        neighbours anyway.

    Returns
    -------
    networkx.Graph with node attr ``cat_label`` (copied from the source graphs),
    edge attr ``weight`` and graph attrs:
        ``persistence``      list[float], one per kept neighbour, in node order
        ``neighbours``       list of kept neighbour ids (same order)
        ``mean_edge_weight`` list[float], target–neighbour weights (same order)
        ``n_windows``        number of training windows used
        ``mean_dynamic_degree`` mean target degree over those windows
        ``n_distinct_neighbours`` distinct neighbours seen over those windows
        ``top_k``            the k actually used
    """
    w0 = max(0, int(w0))
    w1 = min(len(nx_graphs), int(w1))
    windows = nx_graphs[w0:w1]
    n_windows = len(windows)
    if n_windows == 0:
        raise ValueError(
            f"empty training-window range [{w0}, {w1}) for {len(nx_graphs)} graphs"
        )

    nbr_count = defaultdict(int)          # neighbour -> #windows linked to target
    nbr_wsum = defaultdict(float)         # neighbour -> sum of target-edge weights
    pair_cooc = defaultdict(int)          # (u, v) -> #windows both were neighbours
    pair_count = defaultdict(int)         # (u, v) -> #windows edge (u, v) present
    pair_wsum = defaultdict(float)        # (u, v) -> sum of (u, v) weights
    cat_labels = {}
    degrees = []

    for G in windows:
        if target_id not in G:
            degrees.append(0)
            continue
        if 'cat_label' in G.nodes[target_id]:
            cat_labels.setdefault(target_id, G.nodes[target_id]['cat_label'])
        nbrs = [n for n in G.neighbors(target_id) if n != target_id]
        degrees.append(len(nbrs))
        nbr_set = set(nbrs)
        for n in nbrs:
            nbr_count[n] += 1
            nbr_wsum[n] += float(G[target_id][n].get('weight', 1.0))
            if 'cat_label' in G.nodes[n]:
                cat_labels.setdefault(n, G.nodes[n]['cat_label'])
        # Within-star edges of this window (only between direct neighbours).
        for i, u in enumerate(nbrs):
            for v in nbrs[i + 1:]:
                pair_cooc[_canon(u, v)] += 1
        for u, v, data in G.edges(data=True):
            if u in nbr_set and v in nbr_set and u != v:
                key = _canon(u, v)
                pair_count[key] += 1
                pair_wsum[key] += float(data.get('weight', 1.0))

    mean_degree = float(np.mean(degrees)) if degrees else 0.0

    if top_k is None:
        k = int(round(mean_degree))
        if k == 0 and nbr_count:
            k = 1
    else:
        k = int(top_k)
    k = max(0, min(k, len(nbr_count)))

    ranked = sorted(
        nbr_count,
        key=lambda n: (-nbr_count[n], -nbr_wsum[n] / nbr_count[n], repr(n)),
    )
    kept = ranked[:k]

    S = nx.Graph()
    S.add_node(target_id, cat_label=cat_labels.get(target_id, "Unknown Category"))
    persistence, mean_w = [], []
    for n in kept:
        w = nbr_wsum[n] / nbr_count[n]
        S.add_node(n, cat_label=cat_labels.get(n, "Unknown Category"))
        S.add_edge(target_id, n, weight=w)
        persistence.append(nbr_count[n] / n_windows)
        mean_w.append(w)

    kept_set = set(kept)
    for (u, v), cnt in pair_count.items():
        if u in kept_set and v in kept_set:
            cooc = pair_cooc.get((u, v), 0)
            if cooc and cnt / cooc >= within_star_min_cooccurrence:
                S.add_edge(u, v, weight=pair_wsum[(u, v)] / cnt)

    S.graph.update(
        persistence=persistence,
        neighbours=list(kept),
        mean_edge_weight=mean_w,
        n_windows=n_windows,
        mean_dynamic_degree=mean_degree,
        n_distinct_neighbours=len(nbr_count),
        top_k=k,
    )
    return S
