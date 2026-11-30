# PTMantra and PTMantra-Coupling

PTMantra predicts candidate post-translational modification (PTM) sites from protein sequence using adaptive local and distal biochemical sequence context. PTMantra-Coupling scores specified PTM-site pairs on the same protein using frozen site-predictor representations. This repository provides all 20 site predictors (519 trained checkpoints) and the fitted pair classifier. Inference with local sequences runs offline immediately after installation.

**Paper:** *Adaptive Sequence Context Is Almost All You Need for Accurate Prediction of Protein Post-Translational Modifications and Their Crosstalk*
**Authors:** Soumyadeep Ray and Ganesh Bagler

## Install

Use a clean Python 3.10+ environment. Clone this repository (which includes the package, example inputs, and all pretrained checkpoints in `models/`) and install it:

```sh
git clone https://github.com/notfromworld/PTMantra.git
cd PTMantra
python -m pip install -e .
ptmantra list-models
```

By default, the CLI loads checkpoints from `models/` at the repository root. Pass `--model-dir /path/to/models` if you move the `models/` directory or use a non-editable install. The CLI automatically uses CUDA when available. Use `--device cpu` to select CPU and `--batch-size` to set the upper bound on batch size. A working CUDA-enabled PyTorch installation is required for GPU inference.

## Command reference

| Command | Use |
| --- | --- |
| `list-models` | Show predictor IDs, eligible residues and the number of available model folds. |
| `fetch` | Retrieve one or more UniProtKB protein sequences as FASTA. |
| `predict` | Scan eligible residues or score specified sites in FASTA, a sequence or UniProtKB records. |
| `batch-sites` | Score a table of site requests across proteins and PTMs. |
| `couple` | Score one or many specified candidate pairs on the same protein. |

Run `ptmantra <command> --help` to see the options for that command. Prediction commands write tab-separated results to standard output or to the path passed with `--output`.

## Site prediction

```sh
# Scan eligible sites in every FASTA record.
ptmantra predict --fasta examples/proteins.fasta --ptm acetylation --output predictions.tsv

# Scan all 20 PTMs from a multi-protein FASTA.
ptmantra predict --fasta examples/proteins.fasta --ptm all --output all_predictions.tsv

# Score specified sites from a sequence.
ptmantra predict --sequence MACKSTYPHCKAS --ptm acetylation --positions 4,11

# Fetch a UniProtKB FASTA, or fetch and score it in one command.
ptmantra fetch P04637 --output p53.fasta
ptmantra predict --uniprot P04637 --ptm acetylation --positions 382

# Score a batch of site requests with different PTMs and positions.
ptmantra batch-sites --fasta examples/proteins.fasta --requests examples/sites.tsv
```

All positions are one-based. The site output contains the ensemble probability and the call at **0.5**. The ensemble averages the sigmoid probabilities of seeds 43, 44 and 45. Only chemically eligible positions are enumerated during scanning. Explicit site requests must identify an eligible residue. FASTA can include ambiguous amino-acid letters, which are handled by the sequence encoding. UniProtKB fetches require a network connection and accept explicit isoform accessions.

The 17 DeepPTMPred site predictors include their ten outer-fold ensembles. Use `--fold 1` through `--fold 10` for a selected predictor. New sequences use fold 1 by default. To reproduce held-out predictions, use the outer fold assigned to the site in the curated fold tables. S-sulfhydration, O-GlcNAcylation and phosphotyrosine use fixed-split ensembles exposed as fold 1. The N-linked glycosylation model uses the combined UniProt and observed PDB-chain sequence cohort. Prediction takes sequence input in all 20 models.

A batch site TSV contains `ptm`, `position` and one of `id` or `uniprot` per row. `id` is a record name in the supplied FASTA, and `uniprot` requests UniProtKB retrieval. For a table with both columns, fill only one in each row. Results preserve input order.

## PTMantra-Coupling

```sh
# Score a pair on one sequence.
ptmantra couple --sequence MACKSTYPHCKAS --ptm1 acetylation --position1 4 \
  --ptm2 phosphorylation --position2 5

# Score one pair by UniProtKB accession (requires network access).
ptmantra couple --uniprot P04637 --ptm1 acetylation --position1 382 \
  --ptm2 phosphorylation --position2 15

# Score pairs in a TSV, using FASTA IDs or UniProt accessions.
ptmantra couple --fasta examples/proteins.fasta --requests examples/pairs.tsv
```

A pair TSV contains `ptm1`, `position1`, `ptm2`, `position2` and one of `id` or `uniprot` per row. Both endpoints refer to the same protein. The model is symmetric under endpoint reversal, and the output preserves input order.

This repository includes the fitted pair classifier, its feature transformations and the site models it uses. Native endpoint features are available for acetylation, arginine methylation, lysine methylation, serine/threonine phosphorylation, SUMOylation and ubiquitination. For other endpoints, the output indicates fallback through the `native1` and `native2` columns. The standalone O-GlcNAcylation and phosphotyrosine encoders are available through site prediction and are not used as native endpoints by the crosstalk model.

PTMantra-Coupling assigns higher scores to pairs predicted to be more likely to belong to the benchmark’s documented crosstalk class, using its development-selected decision threshold of approximately `0.15053`.

## Python API

```python
from ptmantra.predict import Registry
from ptmantra.coupling import Coupling

models = Registry(device="cpu")
sequence = "MACKSTYPHCKAS"
sites = models.scan("acetylation", sequence, positions=[4, 11])
scores = Coupling(models).score([(sequence, "acetylation", 4, "phosphorylation", 5)])
```

## Study data and reproducibility

The companion Zenodo archive ([doi:10.5281/zenodo.24685181](https://doi.org/10.5281/zenodo.24685181)) contains the benchmark dataset snapshots, curated cohorts with split assignments, held-out predictions and the standalone inference bundle. Use those split assignments and the matching frozen checkpoint fold to reproduce held-out site scores. The curated archive also contains the DeepPCT partitions and protein-grouped development folds.

## Reproducing saved predictions

`models/registry.json` lists all model files, eligible residues and fold assignments. Each site model bundles its feature normalisation parameters in its checkpoint. `models/coupling_protocol.json` records the selected pair classifier, threshold and benchmark scores. `verification.json` records agreement between live inference and the saved site and pair predictions. The CLI sets FP32 matmul precision to `highest`, whereas the DeepPTMPred cross-validation runs used `high` on CUDA with context-length batching, so scores from new inference batches can differ slightly in floating-point precision from stored benchmark values.

## Citation and licensing

If you use PTMantra or PTMantra-Coupling, please cite:

Soumyadeep Ray and Ganesh Bagler, *Adaptive Sequence Context Is Almost All You Need for Accurate Prediction of Protein Post-Translational Modifications and Their Crosstalk*. Zenodo archive: https://doi.org/10.5281/zenodo.24685181.

The [MIT License](LICENSE) covers the PTMantra software and associated documentation. Third-party datasets retain their original attribution and terms.
