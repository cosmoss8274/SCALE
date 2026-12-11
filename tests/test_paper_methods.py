"""Tests covering paper-fidelity components: CD-HIT batch balancing, APE1 Eq. 7,
selectivity penalty wiring, inclusive thresholds, and multi-objective notebook training."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from binderopt.diversity import select_cluster_balanced
from binderopt.models import (
    MultiHeadSurrogate,
    SURROGATE_BACKENDS,
    build_regressor,
)
from binderopt.objectives import ape1_composite, calculate_residue_rsasa
from binderopt.optimizer import ProteinOptimizer
from binderopt.targets import list_targets, load_target
from binderopt.weight_learner import AdaptiveWeightLearner


def test_cluster_balanced_selection_keeps_top_global_plus_cluster_reps():
    # Family A dominates the top 15 scores; Family B and C sit lower.
    fam_a = ["A" * 20] + ["A" * (19 - i) + "C" + "A" * i for i in range(14)]
    fam_b = ["D" * 20, "D" * 19 + "E", "D" * 18 + "EF"]
    fam_c = ["F" * 20, "F" * 19 + "G", "F" * 18 + "GH"]
    seqs = fam_a + fam_b + fam_c
    scores = list(range(len(seqs), 0, -1))

    idx = select_cluster_balanced(
        seqs, scores, batch_size=10, top_global=4, identity_cutoff=0.60, use_cdhit=False
    )
    assert len(idx) == 10 and len(set(idx)) == 10
    # Top 4 globally ranked must be included
    assert idx[:4] == [0, 1, 2, 3]
    chosen_seqs = [seqs[i] for i in idx]
    # Both Family B and Family C representatives must be rescued by round-robin selection
    assert any(s.startswith("DDD") for s in chosen_seqs)
    assert any(s.startswith("FFF") for s in chosen_seqs)


def test_ape1_composite_matches_equation_7():
    obj = ape1_composite()
    metrics = {"rsasa": 0.6, "protein_plddt": 0.9, "i_ptm": 0.85, "lower_pae": -0.2}
    expected = 0.45 * 0.6 + 0.20 * 0.9 + 0.20 * 0.85 + 0.15 * (-0.2)
    assert obj(metrics) == pytest.approx(expected)


def test_calculate_residue_rsasa_on_example_cif():
    root = Path(__file__).resolve().parents[1]
    cif = root / "data/structures/TRKA_r00_0.cif"
    rsasa = calculate_residue_rsasa(str(cif), [1, 5, 10], chain_id="A", n_points=100)
    assert 0.0 <= rsasa <= 1.5


def test_selectivity_reads_configured_penalty_weight():
    opt = ProteinOptimizer.__new__(ProteinOptimizer)
    opt.config = SimpleNamespace(
        metric_weights={"i_ptm": 1.0}, selectivity={"penalty": 1.0}
    )
    scores_p1 = opt._calculate_combined_scores({"i_ptm": [0.8]}, {"i_ptm": [0.3]})
    assert scores_p1 == pytest.approx([0.5])

    opt.config = SimpleNamespace(
        metric_weights={"i_ptm": 1.0}, selectivity={"penalty": 2.5}
    )
    scores_p25 = opt._calculate_combined_scores({"i_ptm": [0.8]}, {"i_ptm": [0.3]})
    assert scores_p25 == pytest.approx([0.05])


def test_weight_learner_thresholds_are_inclusive_and_support_binder_side_iptm():
    learner = AdaptiveWeightLearner(
        {"binder_side_iptm": 0.87, "min_pae_interaction": 2.0}
    )
    ok = learner.define_success(
        {
            "binder_side_iptm": [0.87, 0.86, 0.90],
            "min_pae_interaction": [2.0, 1.5, 2.1],
        }
    )
    assert list(ok) == [True, False, False]


def test_all_paper_and_counterselection_targets_load(monkeypatch, tmp_path):
    for key in [
        "SCALE_ASSETS",
        "SCALE_RESULTS",
        "SCALE_AF3_DB_DIR",
        "SCALE_AF3_MODEL_DIR",
    ]:
        monkeypatch.setenv(key, str(tmp_path / key))
    names = set(list_targets())
    assert {"bhrf1", "sc2rbd", "trka", "myb", "her2", "her2_egfr", "trka_bc"} <= names
    assert load_target("her2_egfr").selectivity["penalty"] == 1.0
    assert load_target("trka_bc").selectivity["penalty"] == 2.5
    assert load_target("bhrf1").af3_thresholds["ptm_binder"] == 0.85
    assert load_target("trka").af3_thresholds["i_ptm"] == 0.80


def test_colab_notebook_trains_surrogate_on_selected_objective():
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks/SCALE_demo_colab.ipynb").read_text())
    codes = [
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in nb["cells"]
        if c["cell_type"] == "code"
    ]
    obj_cell = next(s for s in codes if s.startswith("#@title 4."))
    loop_cell = next(s for s in codes if s.startswith("#@title 6."))
    assert "surrogate_weights" in obj_cell
    assert "metric_weights=active_weights" in loop_cell
    assert "for key in active_weights" in loop_cell


def test_pluggable_surrogate_backends_and_uncertainty():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 6))
    y = 0.5 + 0.2 * X[:, 0] - 0.1 * X[:, 1] + 0.05 * rng.normal(size=24)
    seqs = [f"A{i:02d}" for i in range(24)]

    class StubEmbedder:
        def extract_embeddings(self, batch):
            return X[: len(batch)]

    for backend in SURROGATE_BACKENDS:
        if backend in ("random_forest", "extra_trees", "gradient_boosting"):
            params = {"n_estimators": 10, "random_state": 0}
        elif backend == "mlp":
            params = {"hidden_layer_sizes": (16,), "max_iter": 500, "random_state": 0}
        elif backend == "gp":
            params = {"optimizer": None}
        else:
            params = {}
        reg = build_regressor(backend, params)
        reg.fit(X, y)
        preds = reg.predict(X[:4])
        assert preds.shape == (4,) and np.all(np.isfinite(preds))

    for backend, params in (("random_forest", {"n_estimators": 10, "random_state": 0}), ("gp", {"optimizer": None})):
        model = MultiHeadSurrogate.__new__(MultiHeadSurrogate)
        model.metrics = ["i_ptm"]
        model.surrogate_model = backend
        model.rf_params = params
        model.metric_weights = {"i_ptm": 1.0}
        model.af3_thresholds = {}
        model.heads = {}
        model.is_trained = False
        model.training_history = []
        model.last_train_sequences = None
        model.last_train_embeddings = None
        model.embedding_extractor = StubEmbedder()

        model.train(seqs, {"i_ptm": y.tolist()})
        means, stds = model.predict_with_uncertainty(seqs[:4])
        assert means["i_ptm"].shape == (4,)
        assert stds["i_ptm"].shape == (4,) and np.all(stds["i_ptm"] >= 0)
        ucb = model.predict_combined_score(
            predictions=means, uncertainties=stds, exploration_beta=0.5
        )
        assert np.all(ucb >= means["i_ptm"])

    with pytest.raises(ValueError, match="Unknown surrogate_model"):
        build_regressor("nonexistent_backend")
