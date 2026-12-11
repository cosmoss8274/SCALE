# Metrics and objectives

All objectives return a scalar to maximize. `minimise(name)` negates a metric; `weighted(weights)` combines metrics with explicit signed weights; `selectivity(...)` applies an off-target penalty; and `ape1_composite()` implements the APE1 protein–DNA scoring objective (Methods Eq. 7).

## Structure-prediction metrics

| Name | Definition | Units | Preferred direction |
|---|---|---|---|
| `i_ptm` | Binder–receptor interface pTM | 0–1 | Higher |
| `ptm_binder` | Binder-chain pTM | 0–1 | Higher |
| `min_pae_interaction` | Minimum cross-chain PAE across both directions | Å | Lower |
| `residue_metrics.plddt` | Per-binder-residue pLDDT | 0–1 | Higher |
| `residue_metrics.pae_inter` | Mean PAE from each binder residue to the receptor | Å | Lower |

Each evaluation record stamps the predictor name and version. Missing optional values are stored as `NaN`; objectives require finite inputs. Per-metric scoring models fit only finite labels for each metric. In cluster runs, weighted scores are normalized by the sum of absolute active weights; unmeasured columns are omitted, and rows missing an active metric are excluded from selection.

## AlphaFold 3 structural descriptors

The AlphaFold 3 reader aligns `token_chain_ids` with mmCIF residue identities and averages per-atom pLDDT within each residue. Pass `binder_chain` when the binder is not chain `B`.

| Term | Definition | Sign in weighted score |
|---|---|---|
| `plddt` | Mean binder `1 − pLDDT/100` | Negative |
| `pae_intra` | Symmetrized off-diagonal intra-binder PAE divided by 31 Å | Negative |
| `pae_inter` | Symmetrized mean binder–target PAE divided by 31 Å | Negative |
| `con_intra` | Mean top-k `−log(p_contact)` per binder residue (sequence separation > 5) | Negative |
| `con_inter` | Mean top-k `−log(p_contact)` per binder residue to target | Negative |
| `l_rmsd` | Binder Cα RMSD after target alignment to a reference complex | Negative |
| `rg` | Binder Cα radius of gyration | Task-specific |
| `termini` | Binder N-to-C Cα distance | Task-specific |
| `helix` | Cα `(i, i+3)` geometric helix agreement loss | Task-specific |
| `nll` | Structure-conditioned ProteinMPNN negative log-likelihood | Negative |

Contact terms use AlphaFold 3 predicted 8 Å contact probabilities (12 internal neighbors and 1 interface neighbor by default). Descriptors follow the [AlphaFold 3 output format](https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md) and [ColabDesign](https://github.com/sokrypton/ColabDesign/blob/main/colabdesign/af/loss.py).

## Counterselection

`selectivity(on_target, off_targets, penalty)` computes on-target score minus `penalty` times the highest predicted off-target score (`i_ptm` by default; pass `higher_is_better=False` for lower-is-better metrics). Cluster counterselection runs predict and score on-target and off-target complexes independently.
