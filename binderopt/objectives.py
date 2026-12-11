"""Scalar objectives and weighted metric scores; larger values are preferred."""

from __future__ import annotations

import math
from typing import Callable, Dict, Sequence
import numpy as np

Objective = Callable[[Dict], float]


def _value(metrics, key):
    value = float(metrics[key])
    if not math.isfinite(value):
        raise ValueError(f"Objective requires a finite {key!r} value")
    return value


def maximise(metric: str) -> Objective:
    """Maximise a finite scalar metric."""

    def f(metrics):
        return _value(metrics, metric)

    f.description = f"maximise {metric}"
    return f


def minimise(metric: str) -> Objective:
    """Minimise a finite scalar metric by maximising its negative."""

    def f(metrics):
        return -_value(metrics, metric)

    f.description = f"minimise {metric}"
    return f


def _weights(weights):
    if not weights or any(not math.isfinite(float(w)) for w in weights.values()):
        raise ValueError("Weights must be a nonempty mapping of finite numbers")
    result = {key: float(w) for key, w in weights.items() if w != 0}
    if not result:
        raise ValueError("At least one metric weight must be nonzero")
    return result


def weighted(weights: Dict[str, float]) -> Objective:
    """Weighted sum; assign negative weights to quantities to minimise."""
    weights = _weights(weights)

    def f(metrics):
        return float(sum(w * _value(metrics, key) for key, w in weights.items()))

    f.description = "weighted sum " + ", ".join(
        f"{w:+g}*{key}" for key, w in weights.items()
    )
    return f


def weighted_scores(metrics, weights):
    """Normalised weighted scores for aligned metric columns.

    Columns absent or entirely unmeasured in the batch are inactive. A missing value within an active
    column makes that row ineligible for selection (negative infinity).
    """
    weights = _weights(weights)
    active = {
        key: w
        for key, w in weights.items()
        if key in metrics and not np.isnan(np.asarray(metrics[key], dtype=float)).all()
    }
    if not active:
        raise ValueError("No weighted metrics are available")
    arrays = [np.asarray(metrics[key], dtype=float) for key in active]
    if any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Metric columns must be aligned one-dimensional arrays")
    matrix = np.column_stack(arrays)
    valid = np.isfinite(matrix).all(axis=1)
    scores = np.full(len(matrix), -np.inf)
    coefficients = np.asarray(list(active.values()))
    scores[valid] = matrix[valid] @ coefficients / np.abs(coefficients).sum()
    if not valid.any():
        raise ValueError("No row has finite values for all active weighted metrics")
    return scores


def selectivity(
    on_target: str,
    off_targets: Sequence[str],
    penalty: float = 2.5,
    metric: str = "i_ptm",
    *,
    higher_is_better: bool = True,
) -> Objective:
    """On-target utility minus a nonnegative penalty on the strongest off-target utility."""
    off_targets = tuple(off_targets)
    if (
        not off_targets
        or on_target in off_targets
        or len(set(off_targets)) != len(off_targets)
    ):
        raise ValueError("Provide distinct on-target and off-target names")
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("Off-target penalty must be finite and nonnegative")
    sign = 1 if higher_is_better else -1

    def f(metrics):
        on = sign * _value(metrics[on_target], metric)
        off = max(sign * _value(metrics[target], metric) for target in off_targets)
        return float(on - penalty * off)

    f.description = f"{on_target} {metric} selectivity (penalty={penalty:g})"
    return f


def describe(objective: Objective) -> str:
    """Human-readable objective label."""
    return getattr(
        objective, "description", getattr(objective, "__name__", "custom objective")
    )


# Theoretical maximum solvent-accessible surface areas (A^2; Tien et al., PLOS ONE 2013).
_TIEN_MAX_ASA = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}


def calculate_residue_rsasa(
    structure_file: str,
    mutation_positions: Sequence[int],
    chain_id: str = "A",
    probe_radius: float = 1.4,
    n_points: int = 960,
) -> float:
    """Mean relative solvent-accessible surface area at selected residue positions.

    Computes Shrake-Rupley SASA over all non-water heavy atoms in the complex using
    Biopython and normalises each residue by Tien et al. (2013) maximum ASA.
    """
    from pathlib import Path
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.PDB.SASA import ShrakeRupley

    if not mutation_positions:
        raise ValueError("mutation_positions must be nonempty")
    path = Path(structure_file)
    parser = (
        MMCIFParser(QUIET=True) if path.suffix.lower() == ".cif" else PDBParser(QUIET=True)
    )
    structure = parser.get_structure("complex", str(path))
    model = structure[0]
    for chain in list(model):
        for res in list(chain):
            if res.id[0] == "W" or res.resname.strip() in {"HOH", "WAT"}:
                chain.detach_child(res.id)
    ShrakeRupley(probe_radius=probe_radius, n_points=n_points).compute(model, level="R")
    target_chain = model[chain_id]
    values = []
    for pos in mutation_positions:
        res = target_chain[(" ", int(pos), " ")]
        max_asa = _TIEN_MAX_ASA.get(res.resname.strip().upper())
        if max_asa is None:
            raise ValueError(f"Unsupported amino acid {res.resname!r} at position {pos}")
        values.append(float(res.sasa) / max_asa)
    return float(np.mean(values))


def ape1_composite(
    weights: Dict[str, float] | None = None,
) -> Objective:
    """Composite scoring objective for protein-DNA enzyme optimization.

    Default weights combine normalised mutation-site rSASA (0.45), mean protein pLDDT
    on a 0-1 scale (0.20), mean protein-DNA ipTM (0.20), and negative mean protein-to-DNA
    PAE (0.15).
    """
    w = weights or {
        "rsasa": 0.45,
        "protein_plddt": 0.20,
        "i_ptm": 0.20,
        "lower_pae": 0.15,
    }
    return weighted(w)
