"""Measured score, novelty and batch diversity for the interactive demo."""

import numpy as np

from .diversity import mismatches, nearest, select_diverse


def annotate_distances(history, pool):
    seeds = {h["sequence_id"]: h["sequence"] for h in history if h["round"] == 0}
    for h in history:
        distance = nearest(h["sequence"], pool)
        h["mutations_from_pool"] = distance
        h["identity_to_pool"] = 1 - distance / len(h["sequence"])
        founder = h.get("founder_id", h["sequence_id"])
        if founder in seeds:
            h["mutations_from_founder"] = mismatches(h["sequence"], seeds[founder])


def diverse_portfolio(history, policy, n=5, objective=None):
    """Select a top-scoring diverse subset of measured designs under ``policy``."""
    score_fn = objective or (lambda h: h["i_ptm"])
    candidates = [
        h
        for h in history
        if h["round"] > 0
        and h["mutations_from_pool"] >= policy.counts(len(h["sequence"]))[0]
    ]
    if len(candidates) < n:
        raise ValueError("Not enough measured novel designs for a portfolio")
    try:
        chosen = select_diverse(
            candidates, [score_fn(h) for h in candidates], n, policy
        )
    except RuntimeError:
        groups = [
            [h for h in candidates if h["round"] == r]
            for r in sorted({h["round"] for h in candidates})
        ]
        groups = sorted(
            (g for g in groups if len(g) >= n),
            key=lambda g: -float(np.mean([score_fn(h) for h in g])),
        )
        for group in groups:
            try:
                chosen = select_diverse(
                    group, [score_fn(h) for h in group], n, policy
                )
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError("No full measured portfolio satisfies the constraints")
    originals = {h["sequence_id"]: h for h in candidates}
    return sorted(
        (originals[h["sequence_id"]] for h in chosen), key=lambda h: -score_fn(h)
    )


def plot_trajectory(history, objective, policy, output_path):
    """Plot objective progression, structural confidence, and sequence substitutions."""
    import matplotlib.pyplot as plt
    from .plot_style import apply_figure_style

    apply_figure_style(font="Arial", sizes=(8.5, 7.2, 7.2))
    rounds = sorted({h["round"] for h in history})
    groups = [[h for h in history if h["round"] == r] for r in rounds]
    has_muts = any("mutations_from_pool" in h for h in history)
    ncols = 3 if has_muts else 2
    fig, axes = plt.subplots(1, ncols, figsize=(9.6 if has_muts else 6.8, 2.9))
    blue, teal, grey, amber = "#1F5FBF", "#2B8A6E", "#9AA0A6", "#D97706"

    # Panel a: Objective trajectory (scatter + round median + best so far)
    ax = axes[0]
    ax.scatter(
        [h["round"] for h in history],
        [objective(h) for h in history],
        s=22,
        color=grey,
        edgecolor="white",
        linewidths=0.35,
        alpha=0.85,
        zorder=2,
        label="Design",
    )
    medians = [float(np.median([objective(h) for h in g])) for g in groups]
    best = [max(objective(h) for h in history if h["round"] <= r) for r in rounds]
    ax.plot(
        rounds, medians, "--o", color=teal, lw=1.1, ms=3.0, zorder=3, label="Round median"
    )
    ax.plot(
        rounds, best, "-o", color=blue, lw=1.4, ms=3.6, zorder=4, label="Best so far"
    )
    ax.set(xlabel="Round", ylabel="Objective", xticks=rounds)
    ax.legend(loc="lower right", frameon=False)
    ax.text(-0.18, 1.06, "a", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # Panel b: Structural confidence (ipTM & min interface PAE)
    ax = axes[1]
    for key, colour, label in (
        ("i_ptm", blue, "Interface pTM"),
        ("min_pae_interaction", amber, "Min interface PAE (Å)"),
    ):
        values = [
            np.asarray([h.get(key, float("nan")) for h in g], dtype=float)
            for g in groups
        ]
        finite = [v[np.isfinite(v)] for v in values]
        if not any(v.size for v in finite):
            continue
        meds = [float(np.median(v)) if v.size else float("nan") for v in finite]
        target_ax = ax if key == "i_ptm" else ax.twinx()
        if key != "i_ptm":
            target_ax.spines["right"].set_visible(True)
        target_ax.plot(rounds, meds, "-o", color=colour, lw=1.25, ms=3.3)
        target_ax.set_ylabel(label, color=colour)
        target_ax.tick_params(axis="y", colors=colour)
    ax.set(xlabel="Round", xticks=rounds)
    ax.text(-0.18, 1.06, "b", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # Panel c: Sequence exploration (substitutions from starting pool colored by ipTM)
    if has_muts:
        ax = axes[2]
        rs = [h["round"] for h in history]
        ms = [h.get("mutations_from_pool", 0) for h in history]
        cs = [h.get("i_ptm", float("nan")) for h in history]
        sc = ax.scatter(
            rs,
            ms,
            c=cs,
            cmap="viridis",
            vmin=0.2,
            vmax=0.9,
            s=26,
            edgecolor="white",
            linewidths=0.35,
            zorder=3,
        )
        med_m = [float(np.median([h.get("mutations_from_pool", 0) for h in g])) for g in groups]
        ax.plot(rounds, med_m, "-", color="0.35", lw=1.1, zorder=2)
        cbar = fig.colorbar(sc, ax=ax, pad=0.04, fraction=0.055)
        cbar.set_label("ipTM", fontsize=7.5)
        cbar.ax.tick_params(labelsize=6.8)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.set(xlabel="Round", ylabel="Substitutions from pool", xticks=rounds)
        ax.text(-0.18, 1.06, "c", transform=ax.transAxes, fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig
