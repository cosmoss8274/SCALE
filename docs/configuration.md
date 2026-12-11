# Configuration

Cluster runs use `design.py` (or the installed `scale-design` CLI) with target files in `binderopt/configs/targets/`. Target settings override `binderopt/configs/defaults.yaml`; command-line flags override both.

```bash
# Single-target binder optimization
python design.py --target_name trka --iters 15 --mutants_per_round 30

# Homologous receptor counterselection
scale-design --target_name her2_egfr --iters 15 --mutants_per_round 5
```

Packaged target configurations cover `bhrf1`, `sc2rbd`, `trka`, `myb`, `her2`, `her2_egfr`, and `trka_bc`. Optional cluster-balanced batch selection can be toggled via `diversity_selection.enabled: true` in any target YAML.

Set paths for the external backends you use:

| Environment variable | Location |
|---|---|
| `SCALE_AF3_RUN` | AlphaFold 3 `run_alphafold.py` |
| `SCALE_AF3_DB_DIR` | AlphaFold 3 sequence databases |
| `SCALE_AF3_MODEL_DIR` | AlphaFold 3 model parameters |
| `SCALE_RFDIFFUSION_DIR` | RFdiffusion checkout |
| `SCALE_RFDIFFUSION_PYTHON` | RFdiffusion environment Python |
| `SCALE_PROTEINMPNN_DIR` | ProteinMPNN checkout |
| `SCALE_PROTEINMPNN_PYTHON` | ProteinMPNN environment Python |
| `SCALE_ASSETS` | Initial pools, MSAs and reference structures |
| `SCALE_RESULTS` | Run output directory |

Use `${VARIABLE}` placeholders for site-specific paths in target YAML files. The Colab notebook accepts sequences and candidate libraries directly and does not require these cluster variables.
