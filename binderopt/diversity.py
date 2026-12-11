"""Sequence-distance constraints and cluster-balanced batch selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import shutil
import subprocess
import tempfile


def mismatches(a: str, b: str) -> int:
    if not a or len(a) != len(b):
        raise ValueError(
            "Substitution search requires nonempty, equal-length sequences"
        )
    return sum(x != y for x, y in zip(a, b))


def nearest(sequence, references):
    if not references:
        raise ValueError("A nonempty reference pool is required")
    return min(mismatches(sequence, s) for s in references)


@dataclass(frozen=True)
class DiversityPolicy:
    min_pool_fraction: float = 0.10
    min_batch_fraction: float = 0.10
    min_history_fraction: float = 0.05
    max_per_founder: int = 2
    min_founders: int = 3
    adaptive_parent_steps: bool = True

    def __post_init__(self):
        if any(
            not 0 <= v <= 1
            for v in (
                self.min_pool_fraction,
                self.min_batch_fraction,
                self.min_history_fraction,
            )
        ):
            raise ValueError("Distance fractions must lie in [0, 1]")
        if self.max_per_founder < 1 or self.min_founders < 1:
            raise ValueError("Founder limits must be positive integers")

    def counts(self, length):
        return tuple(
            math.ceil(length * f - 1e-12)
            for f in (
                self.min_pool_fraction,
                self.min_batch_fraction,
                self.min_history_fraction,
            )
        )

    def to_dict(self):
        return asdict(self)


def choose_parents(history, objective, n=5, reference_pool=None, policy=None):
    """Select the highest-scoring representative per founding lineage."""
    if (
        reference_pool is not None
        and policy is not None
        and policy.adaptive_parent_steps
    ):
        eligible, fallback = {}, {}
        for h in sorted(history, key=lambda h: (-objective(h), h["sequence_id"])):
            founder = h.get("founder_id", h["sequence_id"])
            fallback.setdefault(founder, h)
            minimum = policy.counts(len(h["sequence"]))[0]
            if h["round"] > 0 and nearest(h["sequence"], reference_pool) >= minimum:
                eligible.setdefault(founder, h)
        representatives = list(eligible.values())
        representatives.extend(h for f, h in fallback.items() if f not in eligible)
        return representatives[:n]
    best = {}
    for h in sorted(history, key=lambda h: (-objective(h), h["sequence_id"])):
        founder = h.get("founder_id", h["sequence_id"])
        best.setdefault(founder, h)
    return list(best.values())[:n]


def propose_diverse(
    sampler,
    parents,
    reference_pool,
    history,
    policy,
    current_round,
    n_rounds,
    limit=600,
):
    """Generate distance-filtered mutation proposals balanced across parents."""
    if not parents or limit < len(parents):
        raise ValueError("Need parents and at least one proposal slot per parent")
    known = {h["sequence"] for h in history}
    prior_new = [h["sequence"] for h in history if h["round"] > 0]
    minimum, _, prior_minimum = policy.counts(len(parents[0]["sequence"]))
    per_parent = limit // len(parents)
    proposals, seen = [], set()
    for parent in parents:
        parent_sampler = sampler
        if policy.adaptive_parent_steps:
            # Novelty is global; the step size is local. Keep exploring from a
            # seed, then refine a novel design without stepping near the pool.
            parent_is_novel = nearest(parent["sequence"], reference_pool) >= minimum
            lower = max(1, prior_minimum if parent_is_novel else minimum)
            parent_sampler = type(sampler)(
                amino_acids="".join(sampler.amino_acids),
                residue_sampling={
                    **sampler.residue_sampling,
                    "min_mutations": lower,
                    "max_mutations": lower + 4,
                },
                top_n_for_sampling=sampler.top_n_for_sampling,
            )
        accepted = []
        for _ in range(12):
            generated = sorted(
                parent_sampler.generate_candidates(
                    [parent["sequence"]],
                    [parent.get("residue_metrics") or None],
                    current_iteration=current_round,
                    max_iterations=n_rounds,
                )
            )
            random.shuffle(generated)
            for seq in generated:
                if seq in known or seq in seen:
                    continue
                distance = nearest(seq, reference_pool)
                if distance < minimum:
                    continue
                if prior_new and nearest(seq, prior_new) < prior_minimum:
                    continue
                accepted.append(
                    {
                        "sequence": seq,
                        "parent_id": parent["sequence_id"],
                        "founder_id": parent.get("founder_id", parent["sequence_id"]),
                        "mutations_from_parent": mismatches(seq, parent["sequence"]),
                        "mutations_from_pool": distance,
                        "identity_to_pool": 1 - distance / len(seq),
                    }
                )
                seen.add(seq)
                if len(accepted) == per_parent:
                    break
            if len(accepted) == per_parent:
                break
        proposals.extend(accepted)
    if not proposals:
        raise RuntimeError("No proposals satisfy the sequence-distance constraints")
    return proposals


def select_diverse(proposals, scores, n, policy):
    """Select a score-ranked batch satisfying pairwise-distance and lineage caps."""
    if len(scores) != len(proposals) or any(
        not math.isfinite(float(s)) for s in scores
    ):
        raise ValueError("One finite surrogate score is required per proposal")
    required = min(policy.min_founders, n)
    if math.ceil(n / policy.max_per_founder) > len(
        {p["founder_id"] for p in proposals}
    ):
        raise RuntimeError("Too few founders for the requested batch cap")
    order = sorted(
        range(len(proposals)),
        key=lambda i: (-float(scores[i]), proposals[i]["sequence"]),
    )
    selected, counts = [], Counter()
    batch_distance = policy.counts(len(proposals[0]["sequence"]))[1]

    def fits(i):
        p = proposals[i]
        return counts[p["founder_id"]] < policy.max_per_founder and all(
            mismatches(p["sequence"], proposals[j]["sequence"]) >= batch_distance
            for j in selected
        )

    for i in order:
        if not counts[proposals[i]["founder_id"]] and fits(i):
            selected.append(i)
            counts[proposals[i]["founder_id"]] += 1
            if len(counts) >= required:
                break
    if len(counts) < required:
        raise RuntimeError(
            "Not enough distance-separated founders; constraints were not relaxed"
        )
    for i in order:
        if len(selected) == n:
            break
        if i not in selected and fits(i):
            selected.append(i)
            counts[proposals[i]["founder_id"]] += 1
    if len(selected) != n:
        raise RuntimeError(
            "Cannot fill the batch under the distance constraints; no predictions spent"
        )
    return [{**proposals[i], "surrogate_score": float(scores[i])} for i in selected]


def _cluster_cdhit(
    sequences: list[str], identity_cutoff: float = 0.60, executable: str = "cd-hit"
) -> list[list[int]]:
    """Cluster sequences with CD-HIT at ``identity_cutoff``; returns index lists per cluster."""
    word_size = 5 if identity_cutoff >= 0.70 else (4 if identity_cutoff >= 0.60 else 3)
    with tempfile.TemporaryDirectory(prefix="scale_cdhit_") as tmp:
        tmp_path = Path(tmp)
        in_fasta = tmp_path / "candidates.fasta"
        out_prefix = tmp_path / "clustered"
        in_fasta.write_text(
            "".join(f">s{i}\n{seq}\n" for i, seq in enumerate(sequences))
        )
        subprocess.run(
            [
                executable,
                "-i",
                str(in_fasta),
                "-o",
                str(out_prefix),
                "-c",
                f"{identity_cutoff:.2f}",
                "-n",
                str(word_size),
                "-d",
                "0",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        clstr_path = Path(f"{out_prefix}.clstr")
        clusters: list[list[int]] = []
        current: list[int] = []
        for line in clstr_path.read_text().splitlines():
            if line.startswith(">Cluster"):
                if current:
                    clusters.append(current)
                    current = []
            elif ">s" in line:
                tag = line.split(">s", 1)[1].split("...", 1)[0]
                current.append(int(tag))
        if current:
            clusters.append(current)
        return clusters


def _cluster_greedy_identity(
    sequences: list[str], order: list[int], identity_cutoff: float = 0.60
) -> list[list[int]]:
    """Deterministic greedy sequence-identity clustering fallback when cd-hit is unavailable."""
    clusters: list[list[int]] = []
    reps: list[str] = []
    for idx in order:
        seq = sequences[idx]
        placed = False
        for c_i, rep in enumerate(reps):
            if len(seq) == len(rep):
                identity = 1.0 - mismatches(seq, rep) / len(seq)
            else:
                short = min(len(seq), len(rep))
                identity = (
                    sum(a == b for a, b in zip(seq[:short], rep[:short]))
                    / max(len(seq), len(rep))
                )
            if identity >= identity_cutoff:
                clusters[c_i].append(idx)
                placed = True
                break
        if not placed:
            reps.append(seq)
            clusters.append([idx])
    return clusters


def select_cluster_balanced(
    sequences: list[str],
    scores,
    batch_size: int = 30,
    top_global: int = 10,
    identity_cutoff: float = 0.60,
    use_cdhit: bool = True,
) -> list[int]:
    """Select ``top_global`` top-ranked candidates plus round-robin cluster representatives."""
    if len(sequences) != len(scores):
        raise ValueError("One score is required per candidate sequence")
    if not 0.0 < identity_cutoff <= 1.0:
        raise ValueError("identity_cutoff must lie in (0, 1]")
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    n = min(batch_size, len(sequences))
    finite_order = [
        i
        for i in sorted(
            range(len(sequences)),
            key=lambda i: (-float(scores[i]), sequences[i]),
        )
        if math.isfinite(float(scores[i]))
    ]
    if not finite_order:
        raise ValueError("No candidate has a finite score")
    n = min(n, len(finite_order))

    k_top = min(max(0, top_global), n)
    selected = list(finite_order[:k_top])
    selected_set = set(selected)
    if len(selected) == n:
        return selected

    remaining = [i for i in finite_order if i not in selected_set]
    cdhit_bin = shutil.which("cd-hit") if use_cdhit else None
    if cdhit_bin:
        raw_clusters = _cluster_cdhit(
            [sequences[i] for i in remaining],
            identity_cutoff=identity_cutoff,
            executable=cdhit_bin,
        )
        clusters = [
            sorted(
                (remaining[local_idx] for local_idx in cl),
                key=lambda i: (-float(scores[i]), sequences[i]),
            )
            for cl in raw_clusters
        ]
    else:
        clusters = _cluster_greedy_identity(
            sequences, remaining, identity_cutoff=identity_cutoff
        )

    # Order clusters by their best remaining candidate, then sample round-robin.
    clusters.sort(key=lambda cl: (-float(scores[cl[0]]), sequences[cl[0]]))
    pointers = [0] * len(clusters)
    while len(selected) < n:
        progressed = False
        for c_i, cl in enumerate(clusters):
            if pointers[c_i] < len(cl):
                selected.append(cl[pointers[c_i]])
                pointers[c_i] += 1
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break
    return selected
