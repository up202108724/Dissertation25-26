"""
Statistical evaluation of the hybrid GNN forecasters and the baselines.

Design
------
Every model is run on 60 products x 10 seeds.  Seeds are repeated trainings on
the SAME product and test window, so the 10 runs of a product are correlated:
the product, not the run, is the independent unit.  Treating the 600 runs as
independent Friedman blocks inflates the evidence (the Nemenyi critical
difference shrinks with 1/sqrt(N): N = 600 instead of 60 makes it ~3.2x
narrower).  ``seed_dependence`` measures how correlated the seeds are and the
resulting effective number of independent blocks.

Analyses, run for every metric x model family (LSTM head / MLP head):
  1. Seed dependence  - intra-product correlation of the within-block ranks,
                        design effect and effective N of the 600 blocks.
  2. Product level    - PRIMARY.  Seeds averaged per product (N = 60):
                        Friedman, Iman-Davenport, Kendall's W, Nemenyi + CD diagram;
                        pairwise Wilcoxon signed-rank (Holm), rank-biserial r,
                        BCa bootstrap CIs over products.
  3. Hierarchical     - paired bootstrap over all 600 runs, resampling PRODUCTS
     bootstrap          (seeds stay nested): CIs and p-values for mean differences
                        and average ranks (Holm), P(best).
  4. 600 blocks       - the naive (product x seed) Friedman/Nemenyi, kept only to
                        show how much it overstates significance.
  5. Per seed         - Friedman on the 60 products of each seed + rank stability.
  6. Significance comparison of every pair across the testing strategies.
Steps 2-4 are repeated with the GCN z-ablation as a separate model when the CSV
has ablated runs.

Outputs:  Statistical Analysis/Results/<csv name>/
    cd_diagrams/   CD diagrams (PDF + PNG), product level and 600 blocks
    figures/       forest plots, rank CIs, per-seed rank stability
    tables/        CSVs + LaTeX tables
    run_log.txt    full console output

Usage:  python statistical_analysis.py
"""
import contextlib
import io
import os
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scikit_posthocs as sp  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# CONFIG
# =============================================================================
CSV_PATH = os.path.join(HERE, "spearman_inference_fix_with_baselines_dlinear_exog.csv")
METRICS = ["mae", "pocid"]
FAMILIES = ["lstm", "mlp"]
ALPHA = 0.05
N_BOOT = 10000
AGG = "mean"                  # how seeds are collapsed per product ('mean' or 'median')
RESAMPLE_SEEDS = False        # True -> two-stage bootstrap (products, then seeds)
REFERENCE = None              # e.g. {'lstm': 'lstm_baseline', 'mlp': 'mlp_baseline'} -> only vs baseline
RUN_ABLATIONS = True          # also treat ablate_z=True runs as their own model
RANDOM_STATE = 0

OUT_DIR = os.path.join(HERE, "Results", os.path.splitext(os.path.basename(CSV_PATH))[0])
CD_DIR = os.path.join(OUT_DIR, "cd_diagrams")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(OUT_DIR, "tables")

# Graph-free baselines with their own heads, compared inside BOTH families.
# Variants absent from a CSV are simply not matched.
EXTERNAL_BASELINES = ["seasonal_naive", "dlinear_recursive_exog", "patchtst_recursive_exog"]
MODEL_FAMILIES = {
    "lstm": ["lstm_baseline", "graph2vec_lstm", "gcn_lstm", "gat_lstm"] + EXTERNAL_BASELINES,
    "mlp": ["mlp_baseline", "graph2vec_mlp", "gcn_mlp", "gat_mlp"] + EXTERNAL_BASELINES,
}

# Metrics where larger is better; everything else (rmse, mae, ...) is lower-is-better.
HIGHER_IS_BETTER = {"pocid", "r2"}

PRETTY = {
    "lstm_baseline": "LSTM", "graph2vec_lstm": "Graph2Vec-LSTM", "gcn_lstm": "GCN-LSTM",
    "gat_lstm": "GAT-LSTM", "mlp_baseline": "MLP", "graph2vec_mlp": "Graph2Vec-MLP",
    "gcn_mlp": "GCN-MLP", "gat_mlp": "GAT-MLP",
    "seasonal_naive": "Seasonal-Naive", "dlinear_recursive_exog": "DLinear",
    "patchtst_recursive_exog": "PatchTST",
}

# Plot styling (validated categorical slots 1-2; text stays neutral ink)
C_A, C_B = "#2a78d6", "#eb6834"
INK, INK_MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
    "xtick.color": INK_MUTED, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})


def higher_is_better(metric):
    if metric.lower() == "r2_score":
        raise ValueError("'r2_score' holds 0.5*RMSE + 0.25*MAE + 0.25*|bias| (lower is better), "
                         "not R^2; rename it before testing it.")
    return metric.lower() in HIGHER_IS_BETTER


def pretty(name):
    if name.endswith("_ablated"):
        return PRETTY.get(name[:-8], name[:-8]) + " (no z)"
    return PRETTY.get(name, name)


# =============================================================================
# DATA
# =============================================================================
def load_results(data, family=None, ablations=False):
    """Rows of one model family; ablated runs dropped, or renamed '<model>_ablated'."""
    df = pd.read_csv(data) if isinstance(data, str) else data.copy()
    if family not in (None, "all"):
        df = df[df["model_variant"].isin(MODEL_FAMILIES[family])].copy()
    if ablations:
        abl = df["ablate_z"] == True  # noqa: E712  (column mixes bool and NaN)
        df.loc[abl, "model_variant"] = df.loc[abl, "model_variant"] + "_ablated"
    else:
        df = df[(df["ablate_z"] == False) | df["ablate_z"].isna()]  # noqa: E712
    return df


class Cube:
    """
    Dense results X[product, seed, model] for one metric, keeping only products
    that have every model for every seed, so all analyses use the same blocks.
    """

    def __init__(self, df, metric):
        wide = df.pivot_table(index=["product_id", "seed"], columns="model_variant",
                              values=metric, aggfunc="first").dropna()
        per_prod = wide.groupby(level="product_id").size()
        keep = per_prod[per_prod == per_prod.max()].index
        if len(keep) < len(per_prod):
            print(f"[!] {metric}: dropping {len(per_prod) - len(keep)} product(s) with missing runs.")
        wide = wide.loc[keep].sort_index()
        self.metric = metric
        self.hib = higher_is_better(metric)
        self.models = wide.columns.tolist()
        self.products = wide.index.get_level_values("product_id").unique().tolist()
        self.seeds = sorted(wide.index.get_level_values("seed").unique().tolist())
        self.X = wide.values.reshape(len(self.products), len(self.seeds), len(self.models))
        # rank inside every (product, seed) block, 1 = best
        self.R = stats.rankdata(-self.X if self.hib else self.X, axis=2)

    def product_level(self, agg=AGG):
        f = np.median if agg == "median" else np.mean
        return pd.DataFrame(f(self.X, axis=1), index=self.products, columns=self.models)

    def run_level(self):
        P, S, M = self.X.shape
        return pd.DataFrame(self.X.reshape(P * S, M), columns=self.models)

    def seed_level(self, s):
        return pd.DataFrame(self.X[:, s], index=self.products, columns=self.models)


# =============================================================================
# OMNIBUS TESTS
# =============================================================================
def friedman_nemenyi(table, hib, alpha=ALPHA):
    """
    Friedman + Iman-Davenport + Kendall's W + Nemenyi on a blocks x models table.
    Returns (omnibus dict, average ranks (1 = best), Nemenyi p-value matrix).
    Nemenyi is always computed so CD diagrams can be drawn either way.
    """
    n, k = table.shape
    ranks = table.rank(axis=1, method="average", ascending=not hib)
    avg_ranks = ranks.mean().sort_values()
    chi2, p = stats.friedmanchisquare(*[table[m].values for m in table.columns])
    denom = n * (k - 1) - chi2
    ff = (n - 1) * chi2 / denom if denom > 0 else np.inf
    q_alpha = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    omnibus = dict(n_blocks=n, k_models=k, friedman_chi2=chi2, friedman_p=p,
                   iman_davenport_F=ff, iman_davenport_p=stats.f.sf(ff, k - 1, (k - 1) * (n - 1)),
                   kendall_W=chi2 / (n * (k - 1)),
                   nemenyi_CD=q_alpha * np.sqrt(k * (k + 1) / (6 * n)))
    nemenyi = sp.posthoc_nemenyi_friedman(table.values)
    nemenyi.index = nemenyi.columns = table.columns.tolist()
    return omnibus, avg_ranks, nemenyi


def seed_dependence(cube, alpha=ALPHA):
    """
    How far the 600 runs are from independent blocks.

    ICC(1) of each model's within-block rank, with products as groups, averaged
    over models.  Design effect = 1 + (S - 1) * ICC; effective N = P*S / design
    effect is the number of independent blocks the 600 runs are worth.  The
    Nemenyi CD at that N is what the 600-block CD diagram should have used.
    """
    P, S, M = cube.R.shape
    iccs = []
    for j in range(M):
        r = cube.R[:, :, j]
        msb = S * ((r.mean(axis=1) - r.mean()) ** 2).sum() / (P - 1)
        msw = ((r - r.mean(axis=1, keepdims=True)) ** 2).sum() / (P * (S - 1))
        iccs.append((msb - msw) / (msb + (S - 1) * msw))
    icc = float(np.mean(iccs))
    deff = 1 + (S - 1) * icc
    n_eff = P * S / deff
    q_alpha = stats.studentized_range.ppf(1 - alpha, M, np.inf) / np.sqrt(2)
    cd = lambda n: q_alpha * np.sqrt(M * (M + 1) / (6 * n))  # noqa: E731
    return dict(n_products=P, n_seeds=S, rank_icc=icc, design_effect=deff, effective_N=n_eff,
                nemenyi_CD_600=cd(P * S), nemenyi_CD_effective=cd(n_eff), nemenyi_CD_products=cd(P))


# =============================================================================
# PAIRWISE TESTS
# =============================================================================
def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    adj, running = np.empty(len(p)), 0.0
    for k, idx in enumerate(np.argsort(p)):
        running = max(running, (len(p) - k) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def model_pairs(models, reference=None):
    if reference is None:
        return list(combinations(models, 2))
    if reference not in models:
        raise ValueError(f"reference '{reference}' not among models {models}")
    return [(m, reference) for m in models if m != reference]


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation (Kerby, 2014). Positive => d > 0 dominates."""
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def product_level_pairwise(prod, hib, nemenyi, reference=None, alpha=ALPHA, n_boot=N_BOOT,
                           random_state=RANDOM_STATE):
    """
    Wilcoxon signed-rank over products for every pair (Holm-adjusted), with
    rank-biserial r, win/tie/loss counts and a BCa bootstrap CI (over products)
    for the mean improvement.  POSITIVE improvement = model_a is better.
    """
    rng = np.random.default_rng(random_state)
    rows = []
    for a, b in model_pairs(prod.columns.tolist(), reference):
        imp = (prod[a] - prod[b]).values
        imp = imp if hib else -imp
        base = np.abs(prod[b].values)
        rel = np.divide(imp * 100, base, out=np.full_like(imp, np.nan), where=base > 0)
        if np.allclose(imp, 0):
            w_stat, p_w = np.nan, 1.0
        else:
            w_stat, p_w = stats.wilcoxon(imp, zero_method="wilcox", alternative="two-sided")
        try:
            ci = stats.bootstrap((imp,), np.mean, n_resamples=n_boot, method="BCa",
                                 confidence_level=1 - alpha, random_state=rng).confidence_interval
            ci_lo, ci_hi = ci.low, ci.high
        except Exception:
            ci_lo = ci_hi = np.nan
        rows.append(dict(model_a=a, model_b=b, mean_a=prod[a].mean(), mean_b=prod[b].mean(),
                         mean_improvement=imp.mean(), ci_low=ci_lo, ci_high=ci_hi,
                         median_improvement=np.median(imp),
                         mean_rel_improvement_pct=np.nanmean(rel),
                         wins_a=int((imp > 0).sum()), ties=int((imp == 0).sum()),
                         losses_a=int((imp < 0).sum()),
                         wilcoxon_W=w_stat, p_value=p_w, rank_biserial_r=rank_biserial(imp),
                         nemenyi_p=nemenyi.loc[a, b]))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"].values)
    out["significant"] = out["p_holm"] < alpha
    return out


def hierarchical_bootstrap(cube, reference=None, alpha=ALPHA, n_boot=N_BOOT,
                           resample_seeds=RESAMPLE_SEEDS, random_state=RANDOM_STATE):
    """
    Paired bootstrap over all runs with the PRODUCT as resampling unit: each draw
    takes P products with replacement and carries all their seeds along
    (resample_seeds=True also resamples seeds inside each product; resampling the
    top level only is the recommended default for nested data, Ren et al. 2010).

    Pairwise: mean improvement (seed-averaged per product, then over products),
    percentile CI, two-sided bootstrap p (Holm), P(A better), rank difference + CI.
    Per model: average rank (ranked within each run) with CI and P(ranked best).
    Returns (pairwise, rank_summary).
    """
    X, R, models = cube.X, cube.R, cube.models
    P, S, M = X.shape
    pairs = model_pairs(models, reference)
    idx = {m: i for i, m in enumerate(models)}
    ia = np.array([idx[a] for a, _ in pairs])
    ib = np.array([idx[b] for _, b in pairs])

    def stat(Xs, Rs):
        pm = Xs.mean(axis=1)
        diff = pm[:, ia] - pm[:, ib]
        return (diff if cube.hib else -diff).mean(axis=0), Rs.mean(axis=(0, 1))

    obs_imp, obs_rank = stat(X, R)
    rng = np.random.default_rng(random_state)
    boot_imp, boot_rank = np.empty((n_boot, len(pairs))), np.empty((n_boot, M))
    for bi in range(n_boot):
        pi = rng.integers(0, P, P)
        if resample_seeds:
            si = rng.integers(0, S, (P, S))
            boot_imp[bi], boot_rank[bi] = stat(X[pi[:, None], si], R[pi[:, None], si])
        else:
            boot_imp[bi], boot_rank[bi] = stat(X[pi], R[pi])

    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    crossings = np.minimum((boot_imp <= 0).sum(axis=0), (boot_imp >= 0).sum(axis=0))
    boot_rank_diff = boot_rank[:, ib] - boot_rank[:, ia]   # positive = A ranked better
    pairwise = pd.DataFrame(dict(
        model_a=[a for a, _ in pairs], model_b=[b for _, b in pairs],
        mean_improvement=obs_imp,
        ci_low=np.percentile(boot_imp, lo_q, axis=0), ci_high=np.percentile(boot_imp, hi_q, axis=0),
        boot_se=boot_imp.std(axis=0, ddof=1), prob_a_better=(boot_imp > 0).mean(axis=0),
        rank_diff=obs_rank[ib] - obs_rank[ia],
        rank_diff_ci_low=np.percentile(boot_rank_diff, lo_q, axis=0),
        rank_diff_ci_high=np.percentile(boot_rank_diff, hi_q, axis=0),
        p_boot=np.minimum(1.0, 2 * (crossings + 1) / (n_boot + 1)),
    ))
    pairwise["p_holm"] = holm(pairwise["p_boot"].values)
    pairwise["significant"] = pairwise["p_holm"] < alpha

    best = boot_rank.argmin(axis=1)
    ranks = pd.DataFrame(dict(
        model=models, avg_rank=obs_rank,
        rank_ci_low=np.percentile(boot_rank, lo_q, axis=0),
        rank_ci_high=np.percentile(boot_rank, hi_q, axis=0),
        prob_best=[(best == j).mean() for j in range(M)],
        mean_metric=X.mean(axis=(0, 1)),
    )).sort_values("avg_rank").reset_index(drop=True)
    return pairwise, ranks


def per_seed(cube):
    """Friedman over the products of each seed, and each model's average rank per seed."""
    rows, rank_rows = [], {}
    for s, seed in enumerate(cube.seeds):
        omni, avg_ranks, _ = friedman_nemenyi(cube.seed_level(s), cube.hib)
        rank_rows[seed] = avg_ranks
        rows.append(dict(seed=seed, n_products=omni["n_blocks"], friedman_chi2=omni["friedman_chi2"],
                         friedman_p=omni["friedman_p"], best_model=avg_ranks.idxmin(),
                         **{f"rank_{m}": v for m, v in avg_ranks.items()}))
    return pd.DataFrame(rows), pd.DataFrame(rank_rows).T


# =============================================================================
# PLOTS
# =============================================================================
def save(fig, folder, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"))
    plt.close(fig)


def plot_cd(avg_ranks, nemenyi, title, name):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    sp.critical_difference_diagram(avg_ranks.rename(index=pretty),
                                   nemenyi.rename(index=pretty, columns=pretty), ax=ax,
                                   label_fmt_left="{label} ({rank:.2f})  ",
                                   label_fmt_right="  ({rank:.2f}) {label}")
    ax.set_title(title, pad=14)
    save(fig, CD_DIR, name)


def plot_forest(pa, pb, metric, family, name):
    """Mean improvement per pair: product-level (BCa) vs hierarchical bootstrap CIs."""
    pa = pa.reset_index(drop=True)
    pb = pb.set_index(["model_a", "model_b"]).loc[list(zip(pa.model_a, pa.model_b))].reset_index()
    n = len(pa)
    y = np.arange(n)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * n + 1.4))
    ax.axvline(0, color=INK_MUTED, lw=1, zorder=1)
    for df, off, col, lab in ((pa, 0.14, C_A, "product level (BCa CI, Wilcoxon-Holm)"),
                              (pb, -0.14, C_B, "hierarchical bootstrap (Holm)")):
        yy = y + off
        ax.hlines(yy, df.ci_low, df.ci_high, color=col, lw=2, zorder=2)
        for yi, x, s in zip(yy, df.mean_improvement, df.significant):
            ax.plot(x, yi, "o", ms=8, mec=col, mew=2, mfc=col if s else "white", zorder=3)
        ax.plot([], [], "o-", color=col, ms=8, label=lab)
    ax.plot([], [], "o", ms=8, mec=INK_MUTED, mfc=INK_MUTED, label=f"significant (p_Holm < {ALPHA:.2f})")
    ax.plot([], [], "o", ms=8, mec=INK_MUTED, mfc="white", label="not significant")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{pretty(a)} vs {pretty(b)}" for a, b in zip(pa.model_a, pa.model_b)])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"Mean {metric.upper()} improvement of left model (> 0 = left model better)")
    ax.set_title(f"{metric.upper()} | {family.upper()} | pairwise differences, 95% CI")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09 - 0.25 / max(n, 1)), ncol=2,
              frameon=False, fontsize=8.5)
    save(fig, FIG_DIR, name)


def plot_rank_ci(rb, metric, family, name):
    rb = rb.sort_values("avg_rank", ascending=False)
    y = np.arange(len(rb))
    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(rb) + 1.2))
    ax.hlines(y, rb.rank_ci_low, rb.rank_ci_high, color=C_A, lw=2)
    ax.plot(rb.avg_rank, y, "o", ms=8, color=C_A)
    for yi, r, pbst in zip(y, rb.rank_ci_high, rb.prob_best):
        ax.text(r + 0.02, yi, f"P(best)={pbst:.2f}", va="center", fontsize=8.5, color=INK_MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([pretty(m) for m in rb.model])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Average rank (1 = best), 95% product-level bootstrap CI")
    ax.set_title(f"{metric.upper()} | {family.upper()} | rank uncertainty")
    save(fig, FIG_DIR, name)


def plot_seed_stability(seed_ranks, metric, family, name):
    """Dots = average rank within each seed (over products); diamond = mean over seeds."""
    pooled = seed_ranks.mean()
    order = pooled.sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(order) + 1.2))
    for yi, m in enumerate(order):
        xs = seed_ranks[m].values
        ax.plot(xs, np.full_like(xs, yi, dtype=float), "o", ms=6, color=C_A, alpha=0.45, mec="white", mew=0.8)
        ax.plot(pooled[m], yi, "D", ms=8, color=INK)
    ax.plot([], [], "o", color=C_A, alpha=0.6, label="single seed")
    ax.plot([], [], "D", color=INK, label="all seeds")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([pretty(m) for m in order])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Average rank over products (1 = best)")
    ax.set_title(f"{metric.upper()} | {family.upper()} | rank stability across seeds")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, FIG_DIR, name)


# =============================================================================
# LATEX
# =============================================================================
def _fmt_p(p):
    s = "$<$0.001" if p < 0.001 else f"{p:.3f}"
    return r"\textbf{" + s + "}" if p < ALPHA else s


def latex_pairwise(pa, pb, metric, family, n_products):
    pb = pb.set_index(["model_a", "model_b"])
    lines = [
        r"\begin{table}[ht]", r"\centering\small",
        rf"\caption{{Product-level pairwise comparisons ({metric.upper()}, {family.upper()} family, "
        rf"$N={n_products}$ products). "
        r"$\Delta$: mean improvement of the first model (positive = better), 95\% BCa CI over products; "
        r"$r_{rb}$: matched-pairs rank-biserial correlation; W/L: products won/lost; "
        r"$p_{W}$: Wilcoxon signed-rank, Holm-adjusted; $p_{HB}$: hierarchical bootstrap, Holm-adjusted.}",
        rf"\label{{tab:pairwise_{metric}_{family}}}",
        r"\begin{tabular}{lrcrcrr}", r"\toprule",
        r"Comparison & $\Delta$ & 95\% CI & $r_{rb}$ & W/L & $p_{W}$ & $p_{HB}$ \\", r"\midrule",
    ]
    for _, r in pa.iterrows():
        hb = pb.loc[(r.model_a, r.model_b)]
        lines.append(f"{pretty(r.model_a)} vs {pretty(r.model_b)} & {r.mean_improvement:.3f} & "
                     f"[{r.ci_low:.3f}, {r.ci_high:.3f}] & {r.rank_biserial_r:.2f} & "
                     f"{r.wins_a}/{r.losses_a} & {_fmt_p(r.p_holm)} & {_fmt_p(hb.p_holm)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def latex_omnibus(omni):
    lines = [
        r"\begin{table}[ht]", r"\centering\small",
        r"\caption{Friedman tests on product-level blocks ($N=60$, seeds averaged) and, for comparison, "
        r"on the 600 product$\times$seed runs treated as independent blocks. $W$: Kendall's coefficient "
        r"of concordance (product level). $\rho$: intra-product correlation of the runs' ranks; "
        r"$N_{\mathrm{eff}}$: effective number of independent blocks among the 600 runs.}",
        r"\label{tab:omnibus}", r"\begin{tabular}{llrrrrrrr}", r"\toprule",
        r"Metric & Family & $\chi^2_{60}$ & $p_{60}$ & $W$ & $\chi^2_{600}$ & $p_{600}$ & $\rho$ & "
        r"$N_{\mathrm{eff}}$ \\", r"\midrule",
    ]
    for _, r in omni.iterrows():
        lines.append(f"{r.metric.upper()} & {r.model_family.upper()} & {r.friedman_chi2:.2f} & "
                     f"{r.friedman_p:.2e} & {r.kendall_W:.3f} & {r.friedman_chi2_600:.2f} & "
                     f"{r.friedman_p_600:.2e} & {r.rank_icc:.2f} & {r.effective_N:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


# =============================================================================
# MAIN
# =============================================================================
def show(title, table):
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(f"\n{title}\n{table.round(4).to_string(index=False)}")


def analyse(df, metric, family, ablations):
    """All tests for one metric x family.  Returns a dict of result tables."""
    t = f"{metric}_{family}" + ("_ablations" if ablations else "")
    label = " (z-ablation as separate model)" if ablations else ""
    ref = REFERENCE.get(family) if isinstance(REFERENCE, dict) else REFERENCE
    cube = Cube(load_results(df, family, ablations), metric)
    P, S, M = cube.X.shape
    print(f"\n{'=' * 78}\n{metric.upper()} | {family.upper()}{label} | {P} products x {S} seeds, "
          f"{M} models\n{'=' * 78}")

    # 1. seed dependence
    dep = seed_dependence(cube)
    print(f"Seed dependence: rank ICC={dep['rank_icc']:.2f}, design effect={dep['design_effect']:.1f}, "
          f"effective N={dep['effective_N']:.0f} of {P * S} runs | Nemenyi CD: 600 blocks "
          f"{dep['nemenyi_CD_600']:.3f}, effective N {dep['nemenyi_CD_effective']:.3f}, "
          f"{P} products {dep['nemenyi_CD_products']:.3f}")

    # 2. product level (primary)
    prod = cube.product_level()
    omni, r60, n60 = friedman_nemenyi(prod, cube.hib)
    pa = product_level_pairwise(prod, cube.hib, n60, ref)
    print("Product level (primary): average ranks (1 = best)")
    for m, r in r60.items():
        print(f"  {m:<28} {r:.3f}")
    print(f"Friedman chi2={omni['friedman_chi2']:.2f}, p={omni['friedman_p']:.2e} | Iman-Davenport "
          f"F={omni['iman_davenport_F']:.2f}, p={omni['iman_davenport_p']:.2e} | Kendall's "
          f"W={omni['kendall_W']:.3f} | Nemenyi CD={omni['nemenyi_CD']:.3f}")
    show("Pairwise Wilcoxon over products (positive improvement = model_a better; Holm):",
         pa[["model_a", "model_b", "mean_improvement", "ci_low", "ci_high", "mean_rel_improvement_pct",
             "wins_a", "losses_a", "rank_biserial_r", "p_value", "p_holm", "significant"]])
    plot_cd(r60, n60, f"{metric.upper()} - {family.upper()}{label} - product blocks (N={P}), "
                      f"Friedman p={omni['friedman_p']:.1e}", f"cd_{t}_perproduct")
    n60.to_csv(os.path.join(TAB_DIR, f"nemenyi_{t}_perproduct.csv"))

    # 3. hierarchical bootstrap
    pb, rb = hierarchical_bootstrap(cube, ref)
    show("Hierarchical bootstrap: average ranks with product-level CIs:",
         rb[["model", "avg_rank", "rank_ci_low", "rank_ci_high", "prob_best"]])
    show("Hierarchical bootstrap pairwise (Holm):",
         pb[["model_a", "model_b", "mean_improvement", "ci_low", "ci_high", "prob_a_better",
             "rank_diff", "p_boot", "p_holm", "significant"]])
    plot_forest(pa, pb, metric, family, f"forest_{t}")
    plot_rank_ci(rb, metric, family, f"rank_ci_{t}")

    # 4. naive 600 blocks, for comparison only
    omni600, r600, n600 = friedman_nemenyi(cube.run_level(), cube.hib)
    print(f"600 blocks (treats seeds as independent; liberal): Friedman chi2="
          f"{omni600['friedman_chi2']:.1f}, p={omni600['friedman_p']:.2e}, Nemenyi CD="
          f"{omni600['nemenyi_CD']:.3f}")
    plot_cd(r600, n600, f"{metric.upper()} - {family.upper()}{label} - product x seed runs as "
                        f"blocks (N={P * S}, liberal), Friedman p={omni600['friedman_p']:.1e}",
            f"cd_{t}_600blocks")
    n600.to_csv(os.path.join(TAB_DIR, f"nemenyi_{t}_600blocks.csv"))

    # 6. how each strategy judges every pair
    pbi = pb.set_index(["model_a", "model_b"])
    comp = pd.DataFrame([dict(
        model_a=r.model_a, model_b=r.model_b, mean_improvement=r.mean_improvement,
        p_nemenyi_600=n600.loc[r.model_a, r.model_b], p_nemenyi_60=r.nemenyi_p,
        p_wilcoxon_holm_60=r.p_holm, p_hierboot_holm=pbi.loc[(r.model_a, r.model_b)].p_holm,
    ) for r in pa.itertuples()])
    for c in ["nemenyi_600", "nemenyi_60", "wilcoxon_holm_60", "hierboot_holm"]:
        comp[f"sig_{c}"] = comp[f"p_{c}"] < ALPHA
    sig_cols = [c for c in comp if c.startswith("sig_")]
    comp["conclusion_robust"] = comp[sig_cols].nunique(axis=1) == 1
    # robust = the three tests that respect the product structure agree
    comp["conclusion_product_aware"] = comp[["sig_nemenyi_60", "sig_wilcoxon_holm_60",
                                             "sig_hierboot_holm"]].nunique(axis=1) == 1

    if not ablations:
        with open(os.path.join(TAB_DIR, f"latex_pairwise_{metric}_{family}.tex"), "w", encoding="utf-8") as f:
            f.write(latex_pairwise(pa, pb, metric, family, P))

    key = dict(metric=metric, model_family=family)
    omni.update(key, friedman_chi2_600=omni600["friedman_chi2"], friedman_p_600=omni600["friedman_p"],
                nemenyi_CD_600=omni600["nemenyi_CD"], **{k: v for k, v in dep.items()
                                                         if k in ("rank_icc", "design_effect", "effective_N")})
    ranks = pd.DataFrame(dict(model=r60.index, rank_perproduct=r60.values,
                              rank_600blocks=r600.reindex(r60.index).values))
    return dict(omnibus=pd.DataFrame([omni]),
                seed_dependence=pd.DataFrame([{**key, **dep}]),
                average_ranks=ranks.assign(**key),
                productlevel_pairwise=pa.assign(**key),
                hierboot_pairwise=pb.assign(**key),
                hierboot_ranks=rb.assign(**key),
                significance_comparison=comp.assign(**key))


def run(df, ablations):
    suffix = "_ablations" if ablations else ""
    parts = [analyse(df, m, f, ablations) for m in METRICS for f in FAMILIES]
    tables = {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in parts[0]}
    for name, tbl in tables.items():
        lead = ["metric", "model_family"]
        tbl[lead + [c for c in tbl if c not in lead]].to_csv(
            os.path.join(TAB_DIR, f"{name}{suffix}.csv"), index=False)
    if not ablations:
        with open(os.path.join(TAB_DIR, "latex_omnibus.tex"), "w", encoding="utf-8") as f:
            f.write(latex_omnibus(tables["omnibus"]))
    return tables["significance_comparison"]


def main():
    for d in (CD_DIR, FIG_DIR, TAB_DIR):
        os.makedirs(d, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {CSV_PATH}: {len(df)} rows, {df.product_id.nunique()} products, "
          f"{df.seed.nunique()} seeds, variants={sorted(df.model_variant.unique())}")

    comp = run(df, ablations=False)

    # 5. per-seed robustness
    seed_tables = []
    for metric in METRICS:
        for family in FAMILIES:
            st, seed_ranks = per_seed(Cube(load_results(df, family), metric))
            seed_tables.append(st.assign(metric=metric, model_family=family))
            plot_seed_stability(seed_ranks, metric, family, f"seed_stability_{metric}_{family}")
    pd.concat(seed_tables, ignore_index=True).to_csv(os.path.join(TAB_DIR, "per_seed_friedman.csv"), index=False)

    if RUN_ABLATIONS and (df["ablate_z"] == True).any():  # noqa: E712
        run(df, ablations=True)

    show("SIGNIFICANCE COMPARISON (does each pairwise conclusion survive?)",
         comp[["metric", "model_family", "model_a", "model_b", "sig_nemenyi_600", "sig_nemenyi_60",
               "sig_wilcoxon_holm_60", "sig_hierboot_holm", "conclusion_product_aware"]])
    print(f"\nAll outputs written to: {OUT_DIR}")


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    with open(os.path.join(OUT_DIR, "run_log.txt"), "w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(_Tee(sys.stdout, log)):
        main()
