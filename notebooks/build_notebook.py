"""Generate the local and Google Colab interactive notebooks for SCALE."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/cosmoss8274/SCALE"
REPO_BRANCH = "main"
COLAB_NOTEBOOK = "notebooks/SCALE_demo_colab.ipynb"

COLAB_SETUP = r"""
#@title Install SCALE and Boltz-2 { display-mode: "form" }
#@markdown Repository URL (leave unchanged unless running from a fork).
REPO_URL = "__REPO_URL__"  #@param {type:"string"}

import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

started = time.perf_counter()
ROOT = Path("/content/SCALE")
RUN = Path("/content/scale_run")
BOLTZ_ENV = Path("/content/.scale-boltz2-py312")
BOLTZ_VERSION = "2.2.1"

if not ROOT.exists():
    print("Cloning SCALE ...", flush=True)
    subprocess.run(__CLONE_CMD__, check=True)
elif not (ROOT / ".git").is_dir():
    raise RuntimeError(f"{ROOT} exists but is not a Git checkout. Choose a different directory.")

CODE = ROOT / "code" if (ROOT / "code").exists() else ROOT
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
DATA = CODE / "data"
RUN.mkdir(parents=True, exist_ok=True)

print("Installing Python dependencies ...", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "uv", "fair-esm",
     "py3Dmol", "scikit-learn", "biopython", "PyYAML"],
    check=True,
)
uv = [sys.executable, "-m", "uv"]
boltz_python = BOLTZ_ENV / "bin" / "python"
boltz_executable = BOLTZ_ENV / "bin" / "boltz"
if not boltz_python.exists():
    print("Creating isolated Python 3.12 environment for Boltz-2 ...", flush=True)
    subprocess.run(uv + ["venv", "--python", "3.12", str(BOLTZ_ENV)], check=True)

environment_python = json.loads(subprocess.check_output(
    [str(boltz_python), "-c",
     "import json,sys; print(json.dumps(list(sys.version_info[:3])))"],
    text=True,
))
if environment_python[:2] != [3, 12]:
    raise RuntimeError(f"Expected Python 3.12 in {BOLTZ_ENV}; found {environment_python}.")

print(f"Installing Boltz {BOLTZ_VERSION} ...", flush=True)
subprocess.run(
    uv + ["pip", "install", "--python", str(boltz_python), f"boltz=={BOLTZ_VERSION}"],
    check=True,
)
subprocess.run(uv + ["pip", "check", "--python", str(boltz_python)], check=True)
subprocess.run([str(boltz_executable), "--help"], stdout=subprocess.DEVNULL, check=True)
backend_gpu = json.loads(subprocess.check_output(
    [str(boltz_python), "-c",
     "import json,torch; "
     "assert torch.cuda.is_available(), 'CUDA is unavailable in the Boltz environment'; "
     "torch.zeros(1, device='cuda').cpu(); "
     "print(json.dumps({'name': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda}))"],
    text=True,
))

env_bin = str(BOLTZ_ENV / "bin")
path_parts = os.environ.get("PATH", "").split(os.pathsep)
os.environ["PATH"] = os.pathsep.join([env_bin] + [p for p in path_parts if p != env_bin])
for module in ("numpy", "scipy", "sklearn", "esm", "Bio", "yaml", "py3Dmol"):
    importlib.import_module(module)

backend_versions = json.loads(subprocess.check_output(
    [str(boltz_python), "-c",
     "import json; from importlib.metadata import version; "
     "print(json.dumps({p: version(p) for p in ('boltz','torch','numpy')}))"],
    text=True,
))
if backend_versions["boltz"] != BOLTZ_VERSION:
    raise RuntimeError(f"Expected Boltz {BOLTZ_VERSION}; found {backend_versions['boltz']}.")

environment = {
    "kernel_python": sys.version.split()[0],
    "kernel_torch": metadata.version("torch"),
    "backend_python": ".".join(map(str, environment_python)),
    "backend_packages": backend_versions,
    "backend_gpu": backend_gpu,
    "backend_executable": str(boltz_executable),
    "code_commit": subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
    "setup_seconds": round(time.perf_counter() - started, 1),
}
(RUN / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
print("Environment ready (%.1f s)." % environment["setup_seconds"])
print(json.dumps(environment, indent=2))
"""


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def form(source: str):
    cell = code(source)
    cell.metadata["cellView"] = "form"
    return cell


def title_cells(colab: bool):
    raw_base = f"https://raw.githubusercontent.com/cosmoss8274/SCALE/{REPO_BRANCH}"
    colab_href = (
        f"https://colab.research.google.com/github/cosmoss8274/SCALE/blob/{REPO_BRANCH}/{COLAB_NOTEBOOK}"
    )
    return [
        md(
            f'<div align="center">\n'
            f'  <img src="{raw_base}/assets/scale-logo.svg" width="320" alt="SCALE" />\n'
            f'  <p><strong>Fine-grained learning of structure-grounded fitness landscapes enables sample-efficient protein optimization</strong></p>\n'
            f'  <p><a href="{colab_href}"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" /></a></p>\n'
            f'  <img src="{raw_base}/assets/pipeline.png" width="760" alt="SCALE workflow" />\n'
            f'</div>\n\n'
            "Iterative, structure-guided sequence optimization for protein design. "
            "Supply a target sequence, a starting candidate library (CSV or FASTA), "
            "and a scoring objective; SCALE iteratively proposes, ranks, and validates "
            "improved designs with Boltz-2.\n\n"
            "| Setting | Default |\n"
            "|---|---|\n"
            "| Runtime | Google Colab **T4 GPU** (`Runtime > Change runtime type > T4 GPU`) |\n"
            "| Structure predictor | Boltz-2 (`boltz==2.2.1`) |\n"
            "| Built-in example | Human TrkA receptor + 50-design library (15 scaffold families) |\n"
            "| Budget & time | 40 predictions (10 seeds + 6 rounds x 5), ~35–45 min, checkpointed after every design |"
        ),
    ]


def setup_cells(colab: bool):
    cells = [md("## 0. Setup")]

    if colab:
        if REPO_BRANCH == "main":
            clone_cmd = '["git", "clone", "-q", REPO_URL, str(ROOT)]'
        else:
            clone_cmd = (
                f'["git", "clone", "-q", "--branch", "{REPO_BRANCH}", '
                f'"--single-branch", REPO_URL, str(ROOT)]'
            )
        setup_src = (
            COLAB_SETUP.replace("__REPO_URL__", REPO_URL)
            .replace("__CLONE_CMD__", clone_cmd)
            .strip()
        )
        cells.append(form(setup_src))

        cells.append(form(r"""#@title Check GPU availability { display-mode: "form" }
import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "No CUDA GPU detected. Select Runtime > Change runtime type > T4 GPU and rerun."
    )

name = torch.cuda.get_device_name(0)
free, total = torch.cuda.mem_get_info()
print("GPU: %s (%.1f / %.1f GB free)" % (name, free / 1e9, total / 1e9))"""))
    else:
        cells.append(
            code(
                r"""# Local execution (install with: pip install -e ".[notebook]" && pip install boltz==2.2.1)
import sys
from pathlib import Path

CODE = (Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()).resolve()
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
DATA = CODE / "data"
RUN = CODE / "run"
RUN.mkdir(exist_ok=True)

import torch
print("Code:", CODE)
print("GPU :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")"""
            )
        )

    budget = r"""#@title Run settings { display-mode: "form" }
import json
import numpy as np
import matplotlib.pyplot as plt

from binderopt.diversity import DiversityPolicy
from binderopt.plot_style import apply_figure_style

apply_figure_style(font="Arial", sizes=(8.5, 7.2, 7.2))
BLUE, GREY, AMBER = "#1F5FBF", "#9AA0A6", "#D97706"

#@markdown **Prediction budget** (each unit is one complex prediction; ~1 min each on T4 GPU)
N_SEED       = 10   #@param {type:"integer"}
N_ROUNDS     = 6    #@param {type:"integer"}
N_PER_ROUND  = 5    #@param {type:"integer"}
#@markdown **Candidates screened per round**
N_CANDIDATES = 1000  #@param {type:"integer"}
#@markdown **Exploration and diversity constraints** (fractions of binder length)
MIN_POOL_DISTANCE = 0.05  #@param {type:"number"}
MIN_BATCH_DISTANCE = 0.025  #@param {type:"number"}
MIN_HISTORY_DISTANCE = 0.0125  #@param {type:"number"}
MAX_PER_FOUNDER = 3  #@param {type:"integer"}
MIN_FOUNDERS = 2  #@param {type:"integer"}
#@markdown Progressively refine top novel designs across rounds while preserving diversity.
USE_NOVEL_REFINEMENT = True  #@param {type:"boolean"}

policy = DiversityPolicy(
    MIN_POOL_DISTANCE,
    MIN_BATCH_DISTANCE,
    MIN_HISTORY_DISTANCE,
    MAX_PER_FOUNDER,
    MIN_FOUNDERS,
    USE_NOVEL_REFINEMENT,
)

_total = N_SEED + N_ROUNDS * N_PER_ROUND
print("Total predictions: %d (%d initial + %d rounds x %d)" % (_total, N_SEED, N_ROUNDS, N_PER_ROUND))
print("Estimated T4 GPU time: ~%d-%d min (checkpointed after every prediction)" % (_total, int(1.5 * _total)))"""
    cells.append(form(budget))
    return cells


def target_cells(colab: bool):
    structure_default = "data/structures/TRKA_r00_0.cif"
    return [
        md(
            "## 1. Target\n\n"
            "Default target: extracellular immunoglobulin-like domain of human TrkA "
            "(UniProt P04629, residues 282–382; PDB 1WWW)."
        ),
        form(r"""#@title 1. Target sequence { display-mode: "form" }
TARGET_NAME = "TRKA"  #@param {type:"string"}
TARGET_SEQUENCE = "VSFPASVQLHTAVEMHHWCIPFSVDGQPAPSLRWLFNGSVLNETSFIFTEFLEPAANETVRHGCLRLNQPTHVNNGNYTLLAANPFGQASASIMAAFMDNP"  #@param {type:"string"}

#@markdown Use the public MMseqs2 MSA server or provide a local A3M path.
USE_MSA_SERVER = True  #@param {type:"boolean"}
TARGET_MSA = ""  #@param {type:"string"}

TARGET_SEQUENCE = "".join(TARGET_SEQUENCE.split()).upper()
TARGET_MSA = TARGET_MSA or None
if TARGET_MSA and USE_MSA_SERVER:
    raise ValueError("Provide either TARGET_MSA or USE_MSA_SERVER, not both.")

print("%s (%d aa)" % (TARGET_NAME, len(TARGET_SEQUENCE)))
if TARGET_MSA:
    print("Target MSA:", TARGET_MSA)
elif USE_MSA_SERVER:
    print("Target MSA: MMseqs2 server")
else:
    print("Target MSA: single-sequence mode")"""),
        form(
            r'''#@title 1.1 Preview target structure (optional) { display-mode: "form" }
TARGET_STRUCTURE = "'''
            + structure_default
            + r""""  #@param {type:"string"}
TARGET_CHAIN     = "A"  #@param {type:"string"}

import py3Dmol

path = (CODE / TARGET_STRUCTURE) if TARGET_STRUCTURE else None
if path and path.exists():
    view = py3Dmol.view(width=640, height=360, js="https://3dmol.org/build/3Dmol.js")
    view.setBackgroundColor("white")
    view.addModel(path.read_text(), "cif")
    view.setStyle({"chain": TARGET_CHAIN}, {"cartoon": {"color": "#8FA3BF"}})
    view.zoomTo({"chain": TARGET_CHAIN})
    print("%s (chain %s)" % (path.name, TARGET_CHAIN))
    view.show()
else:
    print("No structure file specified; skipping preview.")"""
        ),
    ]


def pool_cells(colab: bool):
    return [
        md(
            "## 2. Starting library\n\n"
            "Load starting binder sequences from a CSV (`sequence` column) or FASTA file. "
            "The built-in TrkA library contains 50 designs across 15 scaffold families."
        ),
        form(r"""#@title 2. Candidate library { display-mode: "form" }
from binderopt.generators import get_generator, GENERATORS

POOL_PATH    = "data/example_pool_trka.csv"  #@param {type:"string"}
SEQ_COLUMN   = "sequence"  #@param {type:"string"}
#@markdown Expected binder length (set 0 to accept any length).
BINDER_LENGTH = 80  #@param {type:"integer"}
#@markdown Optional CSV specifying the exact Round-0 seed subset.
SEED_BATCH_PATH = ""  #@param {type:"string"}

pool_path = Path(POOL_PATH)
if not pool_path.is_absolute():
    pool_path = CODE / pool_path
generator = get_generator(
    "file", path=pool_path, sequence_column=SEQ_COLUMN,
    expect_length=BINDER_LENGTH or None,
)
pool = generator.generate(10_000)

seed_selection = {"mode": "random", "random_seed": 0}
rng = np.random.default_rng(0)
if SEED_BATCH_PATH:
    seed_path = Path(SEED_BATCH_PATH)
    if not seed_path.is_absolute():
        seed_path = CODE / seed_path
    seed_generator = get_generator(
        "file", path=seed_path, sequence_column=SEQ_COLUMN,
        expect_length=BINDER_LENGTH or None,
    )
    seed_designs = seed_generator.generate(10_000)
    if len(seed_designs) != N_SEED or not set(seed_designs) <= set(pool):
        raise ValueError("Explicit starting batch must contain N_SEED unique sequences from the pool")
    seed_selection = {"mode": "explicit", "path": str(seed_path)}
    manifest_path = seed_path.with_suffix(".selection.json")
    if manifest_path.exists():
        seed_selection["selection_manifest"] = json.loads(manifest_path.read_text())
else:
    if len(pool) < N_SEED:
        raise ValueError("Starting pool is smaller than N_SEED")
    seed_designs = [pool[i] for i in rng.choice(len(pool), size=N_SEED, replace=False)]

if len({len(s) for s in pool}) != 1:
    raise ValueError("Substitution-based search requires equal-length sequences")

print("Library: %d designs (%d aa) | Round-0 sample: %d" % (len(pool), len(pool[0]), len(seed_designs)))"""),
    ]


def oracle_cells(colab: bool):
    return [
        md(
            "## 3. Structure predictor\n\n"
            "Configure the structure-prediction backend. This notebook uses **Boltz-2**; "
            "AlphaFold 3 and custom predictors use the same interface (`docs/extending.md`)."
        ),
        form(r"""#@title 3. Structure predictor (Boltz-2) { display-mode: "form" }
from binderopt.oracles import get_oracle, ORACLES
from binderopt.oracles.evaluator import OracleEvaluator

DIFFUSION_SAMPLES = 1  #@param {type:"integer"}
RECYCLING_STEPS   = 3  #@param {type:"integer"}

oracle = get_oracle(
    "boltz2",
    target_sequence=TARGET_SEQUENCE,
    msa_path=TARGET_MSA,
    use_msa_server=USE_MSA_SERVER,
    work_dir=str(RUN / "boltz"),
    diffusion_samples=DIFFUSION_SAMPLES,
    recycling_steps=RECYCLING_STEPS,
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
)
evaluator = OracleEvaluator(oracle, structure_dir=str(RUN / "structures"))
print("Predictor: %s (%s) | available: %s"
      % (type(oracle).__name__, oracle.oracle_version, ", ".join(sorted(ORACLES))))"""),
    ]


def objective_cells(colab: bool):
    return [
        md(
            "## 4. Scoring objective\n\n"
            "Select the optimization objective (single metric, weighted composite, or multi-target selectivity):\n\n"
            "```python\n"
            "maximise('i_ptm')\n"
            "minimise('min_pae_interaction')\n"
            "weighted({'i_ptm': 1.0, 'min_pae_interaction': -0.1})\n"
            "selectivity('TRKA', ['TRKB', 'TRKC'], penalty=2.5)\n"
            "```"
        ),
        form(r"""#@title 4. Objective { display-mode: "form" }
from binderopt.objectives import maximise, minimise, weighted, selectivity, describe

OBJECTIVE = "maximise i_ptm"  #@param ["maximise i_ptm", "minimise min_pae_interaction", "weighted i_ptm - 0.1*pae"]

_OBJECTIVE_SPECS = {
    "maximise i_ptm": (lambda: maximise("i_ptm"), {"i_ptm": 1.0}),
    "minimise min_pae_interaction": (
        lambda: minimise("min_pae_interaction"),
        {"min_pae_interaction": -1.0},
    ),
    "weighted i_ptm - 0.1*pae": (
        lambda: weighted({"i_ptm": 1.0, "min_pae_interaction": -0.1}),
        {"i_ptm": 1.0, "min_pae_interaction": -0.1},
    ),
}
_obj_builder, surrogate_weights = _OBJECTIVE_SPECS[OBJECTIVE]
objective = _obj_builder()
print("Objective:", describe(objective), "| predicted metrics:", list(surrogate_weights))"""),
    ]


def loop_cells(colab: bool):
    return [
        md(
            "## 5. Round 0 — initial evaluation\n\n"
            "Evaluate the initial Round-0 batch with Boltz-2. "
            "Progress is checkpointed to `RUN/history.json` after every prediction."
        ),
        form(r'''#@title 5. Evaluate Round-0 seeds { display-mode: "form" }
import time
from binderopt.oracles.evaluator import sequence_id
from binderopt.oracles.metrics import describe as describe_metrics

HISTORY_PATH = RUN / "history.json"
history = json.loads(HISTORY_PATH.read_text()) if HISTORY_PATH.exists() else []

policy_path = RUN / "search_policy.json"
policy_record = {
    "policy": policy.to_dict(),
    "seed_sequences": seed_designs,
    "reference_pool": pool,
    "n_per_round": N_PER_ROUND,
    "n_rounds": N_ROUNDS,
    "n_candidates": N_CANDIDATES,
}
if history and not policy_path.exists():
    raise RuntimeError("RUN contains results from a different search; choose a fresh directory")
if policy_path.exists() and json.loads(policy_path.read_text()) != policy_record:
    raise RuntimeError("Search settings changed: choose a fresh RUN directory")
policy_path.write_text(json.dumps(policy_record, indent=2))


def save_history():
    HISTORY_PATH.write_text(json.dumps(history, indent=1))


def measure(sequences, rnd, metadata=None):
    """Evaluate sequences and checkpoint after each prediction."""
    done = {h["sequence"] for h in history}
    todo = [s for s in sequences if s not in done]
    if todo and len(todo) < len(sequences):
        print("Resuming: %d/%d already evaluated" % (len(sequences) - len(todo), len(sequences)))
    for n, seq in enumerate(todo, 1):
        t0 = time.time()
        for record in evaluator.evaluate([seq], iteration=rnd):
            details = (metadata or {}).get(seq, {})
            history.append(dict(round=rnd, **record, **details))
            save_history()
            print("  [%d/%d] %s (%.1f min)" % (n, len(todo), describe_metrics(record),
                                              (time.time() - t0) / 60), flush=True)
    return [h for h in history if h["round"] == rnd]


t0 = time.time()
seed_metadata = {
    s: {"founder_id": sequence_id(s, 0), "parent_id": None, "mutations_from_parent": 0}
    for s in seed_designs
}
measured = measure(seed_designs, 0, seed_metadata)
if len(measured) != N_SEED:
    raise RuntimeError("Initial batch incomplete; resolve prediction errors before continuing")
if not measured:
    raise RuntimeError("All initial predictions failed; inspect evaluator.failures[0].")

scores0 = [objective(m) for m in measured]
print("Round 0 complete: %d designs in %.1f min | median %.3f | best %.3f"
      % (len(measured), (time.time() - t0) / 60, np.median(scores0), max(scores0)))
print("Top seed:", describe_metrics(max(measured, key=objective)))'''),
        md(
            "## 6. Iterative optimization\n\n"
            "Run iterative structure-guided optimization across rounds. "
            "Each round proposes variants, prioritizes top candidates, and evaluates the selected batch with Boltz-2."
        ),
        form(
            r"""#@title 6. Run optimization loop { display-mode: "form" }
import random
from binderopt.models import MultiHeadSurrogate
from binderopt.sampling import MultiMetricGuidedSampler
from binderopt.diversity import choose_parents, propose_diverse, select_diverse

random.seed(0)
np.random.seed(0)
active_weights = globals().get("surrogate_weights", {"i_ptm": 1.0})
regressor = MultiHeadSurrogate(
    esm2_model="esm2_t33_650M_UR50D",
    rf_params={"n_estimators": 300, "random_state": 0, "n_jobs": -1},
    metric_weights=active_weights,
    calculate_rmsd=False,
)
minimum_step = max(1, policy.counts(len(pool[0]))[0])
sampler = MultiMetricGuidedSampler(
    top_n_for_sampling=5,
    residue_sampling={
        "combined_mutations_per_seq": 180,
        "random_mutations_per_seq": 0,
        "random_mutations_total": 0,
        "min_mutations": minimum_step,
        "max_mutations": max(minimum_step, minimum_step + 4),
    },
)

for rnd in range(1, N_ROUNDS + 1):
    random.seed(rnd)
    np.random.seed(rnd)
    existing = [h for h in history if h["round"] == rnd]
    if len(existing) == N_PER_ROUND:
        print("Round %d: already complete, skipping" % rnd)
        continue
    t0 = time.time()
    plan_path = RUN / ("round_%02d_plan.json" % rnd)
    previous = [h for h in history if h["round"] < rnd]
    parents = choose_parents(previous, objective, n=5, reference_pool=pool, policy=policy)
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        selected, candidate_count = plan["selected"], plan["candidate_count"]
    else:
        seqs = [h["sequence"] for h in previous]
        train_metrics = {
            key: [h.get(key, float("nan")) for h in previous]
            for key in active_weights
        }
        regressor.train(seqs, train_metrics)
        proposals = propose_diverse(
            sampler, parents, pool, previous, policy, rnd, N_ROUNDS, N_CANDIDATES
        )
        candidates = [p["sequence"] for p in proposals]
        predictions = regressor.predict(candidates)
        predicted = regressor.predict_combined_score(predictions=predictions)
        selected = select_diverse(proposals, predicted, N_PER_ROUND, policy)
        candidate_count = len(candidates)
        plan_path.write_text(json.dumps({"candidate_count": candidate_count, "selected": selected}, indent=2))

    metadata = {p["sequence"]: {k: v for k, v in p.items() if k != "sequence"} for p in selected}
    results = measure([p["sequence"] for p in selected], rnd, metadata)
    if len(results) != N_PER_ROUND:
        raise RuntimeError("Round incomplete; rerun this cell to resume the saved batch")

    guided = sum(bool(h.get("residue_metrics")) for h in parents)
    print("Round %d | %d scored (%d/%d structure-guided) | %.1f min | round best %.3f (overall %.3f)"
          % (rnd, candidate_count, guided, len(parents), (time.time() - t0) / 60,
             max(objective(h) for h in results), max(objective(h) for h in history)))
    print("  substitutions from pool:", [h["mutations_from_pool"] for h in results],
          "| distinct founders:", len({h["founder_id"] for h in results}))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\nFinished: %d designs evaluated across %d rounds." % (len(history), len({h["round"] for h in history})))"""
        ),
    ]


def results_cells(colab: bool):
    cells = [
        md(
            "## 7. Optimization trajectory\n\n"
            "Plot objective progression, interface confidence (`ipTM`, min PAE), "
            "and sequence substitutions across rounds."
        ),
        form(r"""#@title 7. Plot trajectory { display-mode: "form" }
from binderopt.demo_reporting import annotate_distances, plot_trajectory

annotate_distances(history, pool)
save_history()
rounds = sorted({h["round"] for h in history})
fig = plot_trajectory(history, objective, policy, RUN / "trajectory.png")
plt.show()

first = [objective(h) for h in history if h["round"] == 0]
last = [objective(h) for h in history if h["round"] == rounds[-1]]
print("Round 0 median %.3f -> Round %d median %.3f (best %.3f)"
      % (np.median(first), rounds[-1], np.median(last), max(objective(h) for h in history)))"""),
        md("## 8. Top design and 3D complex"),
        form(r"""#@title 8. Inspect top design { display-mode: "form" }
import py3Dmol

new_designs = [h for h in history if h["round"] > 0]
top = max(new_designs or history, key=objective)
seeds_by_id = {h["sequence_id"]: h["sequence"] for h in history if h["round"] == 0}
founder_seq = seeds_by_id.get(top.get("founder_id"))
mut_list = (
    [(i + 1, a, b) for i, (a, b) in enumerate(zip(founder_seq, top["sequence"])) if a != b]
    if founder_seq
    else []
)

pae = top.get("min_pae_interaction", float("nan"))
print("Top design (round %d): objective %.3f | ipTM %.3f | min PAE %s"
      % (top["round"], objective(top), top["i_ptm"], "n/a" if np.isnan(pae) else "%.2f A" % pae))
print("Distance to starting library: %d substitutions (%.1f%% identity)"
      % (top["mutations_from_pool"], 100 * top["identity_to_pool"]))
if mut_list:
    print("Mutations vs founding seed (%d): %s"
          % (len(mut_list), ", ".join(f"{a}{pos}{b}" for pos, a, b in mut_list)))
print("Sequence:", top["sequence"])

structure = top.get("structure_file")
if structure and Path(structure).exists():
    view = py3Dmol.view(width=720, height=420, js="https://3dmol.org/build/3Dmol.js")
    view.setBackgroundColor("white")
    view.addModel(Path(structure).read_text(), "cif")
    view.setStyle({"chain": "A"}, {"cartoon": {"color": "#D4D4D4"}})   # receptor
    view.setStyle({"chain": "B"}, {"cartoon": {"color": BLUE}})        # binder
    if mut_list:
        mut_resis = [pos for pos, _, _ in mut_list]
        view.addStyle(
            {"chain": "B", "resi": mut_resis},
            {"cartoon": {"color": "#D95F02"}, "stick": {"color": "#D95F02", "radius": 0.16}},
        )
    print("3D view: gray = target receptor | blue = designed binder | orange sticks = substitutions from founder")
    view.zoomTo()
    view.show()
else:
    print("(no structure file saved for this design)")"""),
        form(
            r"""#@title 8.1 Export results { display-mode: "form" }
import csv
from binderopt.demo_reporting import diverse_portfolio

FIELDS = [
    "round", "sequence_id", "sequence", "objective", "i_ptm", "ptm_binder",
    "min_pae_interaction", "oracle", "oracle_version", "structure_file",
    "parent_id", "founder_id", "mutations_from_parent", "mutations_from_founder",
    "mutations_from_pool", "identity_to_pool", "surrogate_score",
]
with open(RUN / "trajectory.csv", "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    for h in history:
        writer.writerow({**h, "objective": objective(h)})

(RUN / "run_config.json").write_text(json.dumps({
    "target_name": TARGET_NAME,
    "target_sequence": TARGET_SEQUENCE,
    "objective": describe(objective),
    "oracle": type(oracle).__name__,
    "oracle_version": oracle.oracle_version,
    "n_seed": N_SEED,
    "n_rounds": N_ROUNDS,
    "n_per_round": N_PER_ROUND,
    "n_candidates": N_CANDIDATES,
    "pool": str(pool_path),
    "use_msa_server": USE_MSA_SERVER,
    "seed_selection": seed_selection,
    "diversity_policy": policy.to_dict(),
    "diffusion_samples": DIFFUSION_SAMPLES,
    "recycling_steps": RECYCLING_STEPS,
}, indent=2))

portfolio = diverse_portfolio(history, policy, n=N_PER_ROUND, objective=objective)
with open(RUN / "diverse_portfolio.csv", "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    for h in portfolio:
        writer.writerow({**h, "objective": objective(h)})

print("Saved %d designs to %s" % (len(history), RUN / "trajectory.csv"))
print("Top diverse designs (id | ipTM | substitutions | founder):")
for h in portfolio:
    print("  %s | %.3f | %d | %s"
          % (h["sequence_id"], h["i_ptm"], h["mutations_from_pool"], h["founder_id"]))"""
        ),
    ]

    if colab:
        cells.append(form(r"""#@title Download archive { display-mode: "form" }
import shutil

archive = shutil.make_archive("/content/scale_run", "zip", RUN)
print("%s (%.1f MB)" % (archive, Path(archive).stat().st_size / 1e6))

try:
    from google.colab import files
    files.download(archive)
except ImportError:
    print("Archive saved locally:", archive)"""))

    return cells


def closing_cells(colab: bool):
    return [
        md(
            "## Documentation\n\n"
            "For custom predictors, generators, and cluster AlphaFold 3 campaigns, see "
            "[docs/extending.md](https://github.com/cosmoss8274/SCALE/blob/main/docs/extending.md) "
            "and [docs/configuration.md](https://github.com/cosmoss8274/SCALE/blob/main/docs/configuration.md)."
        )
    ]


def build(colab: bool):
    cells = []
    for section in (
        title_cells,
        setup_cells,
        target_cells,
        pool_cells,
        oracle_cells,
        objective_cells,
        loop_cells,
        results_cells,
        closing_cells,
    ):
        cells.extend(section(colab))

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        }
    )
    if colab:
        nb.metadata["accelerator"] = "GPU"
        nb.metadata["colab"] = {
            "gpuType": "T4",
            "provenance": [],
            "include_colab_link": True,
        }
    else:
        nb.metadata["colab"] = {"provenance": []}
    return nb


def main() -> int:
    for colab, name in ((False, "SCALE_demo.ipynb"), (True, "SCALE_demo_colab.ipynb")):
        nb = build(colab)
        path = HERE / name
        nbf.write(nb, str(path))
        n_code = sum(1 for c in nb.cells if c.cell_type == "code")
        print("wrote %-24s %2d cells (%d code)" % (path.name, len(nb.cells), n_code))
    return 0


if __name__ == "__main__":
    sys.exit(main())
