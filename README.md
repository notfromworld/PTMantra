<div align="center">

<img src="assets/hero-banner.svg" alt="PTMantra & PTMantra-Coupling — Adaptive Sequence Context for Protein PTM Site & Crosstalk Prediction" width="100%"/>

<br/><br/>

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-0a0a0c?style=for-the-badge&logo=python&logoColor=white&labelColor=18181b)](https://www.python.org/)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6%2B-0a0a0c?style=for-the-badge&logo=pytorch&logoColor=white&labelColor=18181b)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0a0a0c?style=for-the-badge&labelColor=18181b)](LICENSE)
[![Zenodo Datasets](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24685181-0a0a0c?style=for-the-badge&logo=zenodo&logoColor=white&labelColor=18181b)](https://doi.org/10.5281/zenodo.24685181)
[![PTM Predictors](https://img.shields.io/badge/PTM_Models-20_(519_Checkpoints)-0a0a0c?style=for-the-badge&labelColor=18181b)](#supported-ptm-predictors)

<p>
  <strong>Adaptive Sequence Context Is Almost All You Need for Accurate Prediction of Protein Post-Translational Modifications and Their Crosstalk</strong>
</p>

<p>
  <a href="https://orcid.org/0009-0005-6558-5104">Soumyadeep Ray</a><sup>1</sup> &nbsp;&middot;&nbsp;
  <a href="https://orcid.org/0000-0003-1924-6070">Ganesh Bagler</a><sup>1,2,3,*</sup>
  <br/>
  <sub>
    <sup>1</sup>Department of Computational Biology, IIIT-Delhi &nbsp;&middot;&nbsp;
    <sup>2</sup>Infosys Centre for Artificial Intelligence, IIIT-Delhi &nbsp;&middot;&nbsp;
    <sup>3</sup>Center of Excellence in Healthcare, IIIT-Delhi
  </sub>
</p>

<p>
  <a href="#overview">Overview</a> &nbsp;&bull;&nbsp;
  <a href="#how-ptmantra-works">How It Works</a> &nbsp;&bull;&nbsp;
  <a href="#installation">Installation</a> &nbsp;&bull;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&bull;&nbsp;
  <a href="#supported-ptm-predictors">20 PTM Models</a> &nbsp;&bull;&nbsp;
  <a href="#benchmark-highlights">Benchmarks</a> &nbsp;&bull;&nbsp;
  <a href="#python-api">Python API</a> &nbsp;&bull;&nbsp;
  <a href="#study-data-and-reproducibility">Reproducibility</a> &nbsp;&bull;&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

**PTMantra** is an accurate, interpretable, sequence-only deep learning framework for predicting protein **post-translational modification (PTM) sites**, and **PTMantra-Coupling** extends its frozen site representations to score **intra-protein PTM crosstalk**.

Rather than relying on heavy pretrained protein language models (PLMs) or predicted 3D structural descriptors, PTMantra learns multiscale local and distal biochemical sequence context through **Elastic Halo Convolution**, adaptive target-relative positional encoding, and far-to-near masked GRU aggregation — using just **314,230 trainable parameters** per ensemble member.

This repository ships with the complete installable package, CLI, Python API, **all 20 site predictors (519 frozen checkpoints)**, and the fitted **PTMantra-Coupling** crosstalk classifier. Local FASTA and sequence inference runs **100% offline** immediately after installation.

### Key Highlights

| Capability | Result |
| :--- | :--- |
| **Compact & Sequence-Only** | **314,230** trainable parameters per member; uses amino-acid identity + 6 biochemical descriptors with **zero PLM or 3D structure overhead**. |
| **Multi-PTM Site Prediction** | Surpasses multimodal **DeepPTMPred** on **6/8 macro-averaged metrics** (MCC **0.551** vs 0.481; Accuracy **0.853** vs 0.794), winning **15/17 tasks** each in MCC and Accuracy using a single uniform **0.5** threshold. |
| **Distal Context Generalisation** | On protein-disjoint **S-sulfhydration**, adding adaptive distal context raises MCC from **0.558 → 0.630** (AUROC **0.880**, AP **0.863**). |
| **Unified S/T/Y O-GlcNAc & pTyr** | Introduces a unified sequence-based **O-GlcNAcylation** predictor covering **Ser, Thr, and Tyr** (MCC **0.461**, AUROC **0.832**) alongside a dedicated **Phosphotyrosine** predictor (AUROC **0.782**) under CD-HIT 40% cluster separation. |
| **PTM Crosstalk Transfer** | **PTMantra-Coupling** achieves the highest reported **AUROC (0.842)** and **MCC (0.257)** on the DeepPCT test benchmark using frozen site encoders and an order-invariant bilinear layer. |
| **Long-Sequence Scaling** | Profiled on synthetic proteins up to **32,000 residues** (**0.33 s** single-site latency and **33.8 MiB** peak GPU memory on an RTX 4070 SUPER). |

---

## How PTMantra Works

<div align="center">
  <img src="assets/ptmantra-demo.gif" alt="Animated workflow showing PTMantra adaptive halo site prediction and PTMantra-Coupling intra-protein crosstalk scoring" width="100%"/>
  <br/>
  <sub>
    <b>Site prediction &amp; crosstalk:</b> <b>PTMantra</b> learns adaptive local and distal biochemical sequence context via Elastic Halo sampling to score candidate PTM sites, and <b>PTMantra-Coupling</b> transfers frozen site representations to score intra-protein PTM crosstalk.
  </sub>
</div>

<br/>

<div align="center">
  <img src="assets/ptm-chemistry.gif" alt="Animated chemical side-chain transformations from native Lysine, Serine, and Cysteine to acetylated, phosphorylated, and S-sulfhydrated PTM states" width="100%"/>
  <br/>
  <sub>
    <b>Native-to-PTM side-chain chemistry:</b> Representative covalent transformations predicted by PTMantra — Lysine acetylation (<code>–NH₃⁺ → –NH–COCH₃</code>), Serine phosphorylation (<code>–OH → –O–PO₃²⁻</code>), and Cysteine S-sulfhydration (<code>–SH → –S–SH</code>).
  </sub>
</div>

<br/>

<details>
<summary><b>View Full Manuscript Architecture Diagram (Figure 1)</b></summary>
<br/>
<div align="center">
  <img src="assets/architecture.png" alt="PTMantra full architecture diagram" width="98%"/>
</div>
</details>

---

## Installation

Use a clean **Python 3.10+** environment. Cloning this repository downloads the package, example inputs, and all pretrained checkpoints in `models/` (~642 MB):

```bash
git clone https://github.com/notfromworld/PTMantra.git
cd PTMantra
python -m pip install -e .
ptmantra list-models
```

<details>
<summary><b>Environment & Hardware Notes</b></summary>

- **Core dependencies:** `numpy>=1.24`, `torch>=2.6`, `scipy>=1.11`, `scikit-learn>=1.4`.
- **Automatic GPU acceleration:** The CLI automatically selects CUDA when a CUDA-enabled PyTorch installation is available. Pass `--device cpu` (or `--device cuda:0`) to choose explicitly, `--batch-size` to bound batch size, and `--threads` to configure PyTorch CPU threads.
- **Custom checkpoint path:** By default, `ptmantra` loads checkpoints from `models/` at the repository root. Pass `--model-dir /path/to/models` if you relocate `models/` or perform a non-editable install.

</details>

---

## Quick Start

### CLI Command Reference

| Command | Description |
| :--- | :--- |
| `ptmantra list-models` | Display all 20 predictor IDs, display names, eligible residues, and available folds. |
| `ptmantra fetch` | Retrieve one or more UniProtKB protein sequences as FASTA (supports isoform accessions). |
| `ptmantra predict` | Scan all eligible residues or score specified one-based positions from FASTA, raw sequence, or UniProtKB. |
| `ptmantra batch-sites` | Score a TSV table of mixed proteins, PTMs, and one-based positions in input order. |
| `ptmantra couple` | Score one or many candidate PTM pairs on the same protein with **PTMantra-Coupling**. |

Run `ptmantra <command> --help` to inspect all flags. Prediction commands stream tab-separated results to `stdout` or write to the file specified via `-o` / `--output`.

---

### 1. PTM Site Prediction (`predict` & `batch-sites`)

```bash
# Scan all eligible Lysine (K) sites in a FASTA file for acetylation
ptmantra predict --fasta examples/proteins.fasta --ptm acetylation --output predictions.tsv

# Scan across all 20 PTM predictors in a single command
ptmantra predict --fasta examples/proteins.fasta --ptm all --output all_predictions.tsv

# Score specific one-based residues directly from an inline sequence
ptmantra predict --sequence MACKSTYPHCKAS --ptm acetylation --positions 4,11

# Fetch a UniProtKB record, or fetch & score TP53 (P04637) K382 directly
ptmantra fetch P04637 --output p53.fasta
ptmantra predict --uniprot P04637 --ptm acetylation --positions 382

# Score a mixed batch of proteins, PTMs, and positions from a TSV
ptmantra batch-sites --fasta examples/proteins.fasta --requests examples/sites.tsv
```

**Details & output schema:**
- All residue positions are **one-based**. Ensemble probability averages sigmoid outputs across seeds `43`, `44`, and `45`, with a uniform positive call at **`>= 0.5`**.
- Scanning enumerates only chemically eligible residues; explicit `--positions` requests must match an eligible residue. Ambiguous amino-acid letters in FASTA inputs are handled by the encoder.
- Output TSV columns: `protein_id`, `ptm`, `position`, `residue`, `probability`, `call_at_0_5`, `fold`.
- Batch site TSVs require columns `ptm`, `position`, and either `id` (matching a supplied FASTA header) or `uniprot` (for UniProtKB retrieval — populate only one per row if both columns are present). Results preserve input order.

---

### 2. Intra-Protein PTM Crosstalk (`couple`)

```bash
# Score a candidate PTM pair on an inline sequence
ptmantra couple --sequence MACKSTYPHCKAS \
  --ptm1 acetylation --position1 4 \
  --ptm2 phosphorylation --position2 5

# Score a pair directly via UniProtKB accession (e.g., TP53 K382 Ac & S15 Phos)
ptmantra couple --uniprot P04637 \
  --ptm1 acetylation --position1 382 \
  --ptm2 phosphorylation --position2 15

# Score a batch of candidate pairs from a TSV file
ptmantra couple --fasta examples/proteins.fasta --requests examples/pairs.tsv
```

**Details & output schema:**
- Pair TSVs require `ptm1`, `position1`, `ptm2`, `position2`, and either `id` or `uniprot` per row. Both endpoints refer to the same protein, and predictions are **strictly symmetric** under endpoint reversal (`(1, 2) == (2, 1)`).
- Output TSV columns: `protein_id`, `ptm1`, `position1`, `residue1`, `native1`, `ptm2`, `position2`, `residue2`, `native2`, `distance`, `score`, `call`, `threshold`.
- Native frozen site-encoder features are used for **6 PTM types** (`acetylation`, `arg_methylation`, `lys_methylation`, `phosphorylation`, `sumoylation`, `ubiquitination`; `methylation` automatically resolves to `lys_methylation` on `K` or `arg_methylation` on `R`). Other endpoints gracefully fall back to baseline sequence-separation features, indicated by `native1=0` or `native2=0`.
- Higher scores indicate greater likelihood of the benchmark's documented crosstalk class, using the development-selected classification threshold **`0.150533`** (`models/coupling_protocol.json`).

---

## Supported PTM Predictors

All **20 predictors** (519 checkpoints total = 3 seeds × 173 released ensembles) run purely from amino-acid sequence:

| Predictor ID | PTM Category | Eligible Residues | Folds | Split Protocol | Coupling Native |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `acetylation` | Acetylation | `K` | 1–10 | DeepPTMPred 10-fold | ● |
| `arg_methylation` | Arginine methylation | `R` | 1–10 | DeepPTMPred 10-fold | ● |
| `citrullination` | Citrullination | `R` | 1–10 | DeepPTMPred 10-fold | — |
| `crotonylation` | Crotonylation | `K` | 1–10 | DeepPTMPred 10-fold | — |
| `gamma_carboxyglutamic_acid` | Gamma-carboxylation | `E` | 1–10 | DeepPTMPred 10-fold | — |
| `glutarylation` | Glutarylation | `K` | 1–10 | DeepPTMPred 10-fold | — |
| `glutathionylation` | S-glutathionylation | `C` | 1–10 | DeepPTMPred 10-fold | — |
| `hydroxylation` | Hydroxylation | `P` | 1–10 | DeepPTMPred 10-fold | — |
| `lys_methylation` | Lysine methylation | `K` | 1–10 | DeepPTMPred 10-fold | ● |
| `malonylation` | Malonylation | `K` | 1–10 | DeepPTMPred 10-fold | — |
| `n_linked_glycosylation` | N-linked glycosylation | `N` | 1–10 | DeepPTMPred 10-fold (UniProt + PDB chains) | — |
| `o_glcnac` | O-GlcNAcylation | `S, T, Y` | 1 | Fixed CD-HIT 40% cluster split | — |
| `o_linked_glycosylation` | O-linked glycosylation | `S, T` | 1–10 | DeepPTMPred 10-fold | — |
| `phosphorylation` | Phosphorylation (Ser/Thr) | `S, T` | 1–10 | DeepPTMPred 10-fold | ● |
| `phosphotyrosine` | Phosphotyrosine | `Y` | 1 | Fixed CD-HIT 40% cluster split | — |
| `s_nitrosylation` | S-nitrosylation | `C` | 1–10 | DeepPTMPred 10-fold | — |
| `succinylation` | Succinylation | `K` | 1–10 | DeepPTMPred 10-fold | — |
| `sulfhydration` | S-sulfhydration | `C` | 1 | Fixed protein-disjoint split | — |
| `sumoylation` | SUMOylation | `K` | 1–10 | DeepPTMPred 10-fold | ● |
| `ubiquitination` | Ubiquitination | `K` | 1–10 | DeepPTMPred 10-fold | ● |

> **Tip:** New sequences default to `--fold 1`. To reproduce held-out DeepPTMPred benchmark scores, pass `--fold 1` through `--fold 10` matching each site's assigned outer fold in the Zenodo archive. Common aliases (e.g., `arginine_methylation`, `lysine_methylation`, `s_sulfhydration`, `s_glutathionylation`, `gamma_carboxylation`, `oglcnac`, `o_glcnacylation`) are automatically normalised.

---

## Benchmark Highlights

### 1. Multi-PTM Prediction (17 DeepPTMPred Tasks, Macro-Averaged Across 10 Outer Folds)

| Metric | **PTMantra** *(uniform 0.5 cutoff)* | DeepPTMPred *(multimodal)* | PTMantra Wins |
| :--- | :---: | :---: | :---: |
| **MCC** | **0.551** | 0.481 | **15 / 17** |
| **Accuracy** | **0.853** | 0.794 | **15 / 17** |
| **AUROC** | **0.864** | 0.849 | 7 / 17 |
| **Average Precision (AP)** | 0.779 | **0.787** | 7 / 17 |
| **Precision** | **0.755** | 0.649 | **12 / 17** |
| **Sensitivity** | 0.711 | **0.773** | 8 / 17 |
| **Specificity** | **0.826** | 0.768 | **11 / 17** |
| **F1-score** | **0.722** | 0.671 | **12 / 17** |

<details>
<summary><b>Per-Task Breakdown Across All 17 DeepPTMPred Tasks (Table 2)</b></summary>

<br/>

| PTM | MCC *(PTMantra / DeepPTMPred / PTMPrediction)* | AUROC *(PTMantra / DeepPTMPred / PTMPrediction)* | AP *(PTMantra / DeepPTMPred)* |
| :--- | :---: | :---: | :---: |
| Acetylation | **0.513** / 0.502 / 0.220 | 0.865 / **0.873** / 0.620 | 0.954 / **0.957** |
| Arginine methylation | **0.657** / 0.562 / 0.400 | 0.903 / **0.909** / 0.710 | 0.812 / **0.820** |
| Citrullination | 0.219 / **0.254** / 0.120 | 0.708 / **0.778** / 0.610 | 0.307 / **0.390** |
| Crotonylation | 0.489 / 0.195 / **0.490** | **0.920** / 0.780 / 0.740 | **0.986** / 0.942 |
| Gamma-carboxylation | **0.919** / 0.696 / 0.670 | **0.994** / 0.906 / 0.830 | **0.994** / 0.917 |
| Glutarylation | 0.377 / **0.379** / 0.180 | 0.758 / **0.769** / 0.600 | 0.617 / **0.658** |
| S-glutathionylation | **0.614** / 0.579 / 0.200 | **0.890** / 0.875 / 0.600 | **0.825** / 0.813 |
| Hydroxylation | **0.841** / 0.800 / 0.750 | **0.969** / 0.965 / 0.880 | **0.965** / 0.949 |
| Lysine methylation | **0.614** / 0.611 / 0.410 | 0.891 / **0.899** / 0.700 | 0.852 / **0.866** |
| Malonylation | **0.651** / 0.646 / 0.300 | 0.910 / **0.916** / 0.650 | 0.857 / **0.876** |
| N-linked glycosylation | **0.269** / 0.116 / 0.200 | **0.681** / 0.495 / 0.620 | 0.909 / **0.912** |
| O-linked glycosylation | **0.530** / 0.389 / 0.270 | 0.868 / **0.910** / 0.720 | 0.577 / **0.638** |
| Phosphorylation (S/T) | **0.409** / 0.305 / 0.240 | 0.885 / **0.896** / 0.720 | **0.412** / 0.398 |
| S-nitrosylation | **0.537** / 0.518 / 0.170 | 0.844 / **0.846** / 0.580 | 0.758 / **0.788** |
| Succinylation | **0.606** / 0.549 / 0.220 | **0.876** / 0.859 / 0.610 | **0.864** / 0.850 |
| SUMOylation | **0.523** / 0.518 / 0.300 | 0.844 / **0.888** / 0.660 | 0.658 / **0.723** |
| Ubiquitination | **0.604** / 0.553 / 0.260 | **0.880** / 0.865 / 0.630 | **0.896** / 0.890 |

</details>

### 2. Generalisation Benchmarks (Protein-Disjoint & CD-HIT 40% Cluster-Separated)

| Benchmark / Variant | Split Protocol | Test Candidates | MCC *(0.5)* | AUROC | AP |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **S-sulfhydration** *(local-only control)* | Protein-disjoint | 1,025 | 0.5581 | 0.8492 | 0.8222 |
| **S-sulfhydration** *(+ fixed distal context)* | Protein-disjoint | 1,025 | 0.6275 | 0.8789 | 0.8608 |
| **S-sulfhydration** *(full adaptive PTMantra)* | Protein-disjoint | 1,025 | **0.6304** | **0.8798** | **0.8631** |
| **O-GlcNAcylation (S / T / Y)** | CD-HIT 40% | 16,648 | **0.4611** | **0.8323** | **0.6474** |
| **Phosphotyrosine (Y)** | CD-HIT 40% | 87,916 | **0.3738** | **0.7821** | **0.5448** |

### 3. Intra-Protein PTM Crosstalk (DeepPCT Released Test Partition, 447 Pairs)

| Predictor | Inputs Used | MCC | AUROC | AUPR | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **PTMantra-Coupling** | Frozen sequence-only site encoders + separation | **0.257** | **0.842** | 0.187 *(AP 0.207)* | 0.231 |
| DeepPCT AF3 | ESM-2 + AlphaFold3 structure features | 0.245 | 0.777 | **0.278** | **0.258** |
| DeepPCT AF2 | ESM-2 + AlphaFold2 structure features | 0.210 | 0.762 | 0.240 | 0.235 |
| DeepPCT sequence | ESM-2 sequence embeddings | 0.209 | 0.733 | 0.238 | 0.167 |
| PTM-Xseq | Sequence features | 0.233 | 0.688 | 0.166 | 0.252 |

---

## Python API

Integrate PTM site scanning and pairwise crosstalk scoring directly in Python:

```python
from ptmantra.predict import Registry
from ptmantra.coupling import Coupling

# Load the frozen model registry ("auto" uses CUDA if available, else CPU)
models = Registry(device="auto")
sequence = "MACKSTYPHCKAS"

# 1. Score specific candidate sites (or omit `positions` to scan all eligible residues)
sites = models.scan("acetylation", sequence, positions=[4, 11], fold=1)
for s in sites:
    print(f"{s.residue}{s.position}: p={s.probability:.4f} (call={int(s.probability >= 0.5)})")

# 2. Score intra-protein PTM crosstalk pairs
coupling = Coupling(models)
results = coupling.score([
    (sequence, "acetylation", 4, "phosphorylation", 5),
])
for pair, score in results:
    print(
        f"{pair.left.ptm}@{pair.left.residue}{pair.left.position} <-> "
        f"{pair.right.ptm}@{pair.right.residue}{pair.right.position} "
        f"(Δd={pair.distance}): score={score:.4f}, call={int(score >= coupling.threshold)}"
    )
```

---

## Study Data and Reproducibility

The companion Zenodo dataset archive ([doi:10.5281/zenodo.24685181](https://doi.org/10.5281/zenodo.24685181)) provides the complete benchmark snapshots and curated evaluation folds:

| Archive | Size | Contents |
| :--- | :---: | :--- |
| `original_datasets.zip` | 111.6 MB | Original study input files with source notes (DeepPTMPred, DeepPCT, Sul-BertGRU, O-GlcNAc Atlas, and dbPTM-attributed phosphorylation export). |
| `curated_datasets_and_folds.zip` | 90.4 MB | Validated sequences, site coordinates, split assignments, and held-out predictions across all 181,001 retained DeepPTMPred sites, protein-disjoint S-sulfhydration, CD-HIT-40 O-GlcNAcylation & phosphotyrosine, and the 12,673 / 447 DeepPCT benchmark. |

### Verification & Numerical Precision Notes

- [`models/registry.json`](models/registry.json) indexes all 519 checkpoint files, eligible residues, and fold assignments. Each checkpoint bundles its own local/distal feature normalisation parameters.
- [`models/coupling_protocol.json`](models/coupling_protocol.json) documents the fitted PTMantra-Coupling configuration, threshold (`0.15053334008442334`), and benchmark metrics.
- [`verification.json`](verification.json) records live-inference replay agreement across all 20 site predictors (170 released ensembles, 367 held-out sites) and all 447 DeepPCT test pairs (`coupling_all_calls_match: true`, cached max error `0.0`, fresh max error `7.89e-09`).
- The CLI sets FP32 matmul precision to `highest` with TF32 disabled, whereas the original DeepPTMPred CUDA cross-validation runs used `high` precision with context-length batching; newly batched scores can therefore differ slightly at floating-point tolerance (`~10⁻⁴`). Replaying exact CUDA precision & batching reproduces stored values to machine precision (`1.11e-16`).

---

## Repository Structure

```text
PTMantra/
├── assets/                     # Monochrome Liquid Glass hero, workflow & PTM chemistry animations
├── examples/                   # Sample FASTA, site-batch TSV, and pair-batch TSV inputs
├── models/                     # 20 site predictors (519 checkpoints), coupling.npz & protocols
├── src/ptmantra/               # Installable Python package & CLI implementation
├── pyproject.toml              # Package metadata and dependencies
├── verification.json           # Live inference vs. saved manuscript prediction audit
└── LICENSE                     # MIT License
```

---

## Citation

If you use **PTMantra**, **PTMantra-Coupling**, or the curated study archive in your research, please cite:

```bibtex
@article{ray2026ptmantra,
  title   = {Adaptive Sequence Context Is Almost All You Need for Accurate Prediction of Protein Post-Translational Modifications and Their Crosstalk},
  author  = {Ray, Soumyadeep and Bagler, Ganesh},
  year    = {2026},
  note    = {Software: \url{https://github.com/notfromworld/PTMantra}; Datasets: \url{https://doi.org/10.5281/zenodo.24685181}}
}
```

> **Plain text:** Soumyadeep Ray and Ganesh Bagler. *Adaptive Sequence Context Is Almost All You Need for Accurate Prediction of Protein Post-Translational Modifications and Their Crosstalk*. GitHub: [https://github.com/notfromworld/PTMantra](https://github.com/notfromworld/PTMantra); Zenodo datasets: [https://doi.org/10.5281/zenodo.24685181](https://doi.org/10.5281/zenodo.24685181).

Please also cite the original benchmark sources (DeepPTMPred, DeepPCT, Sul-BertGRU, O-GlcNAc Atlas, and dbPTM) when reusing their data.

---

## License and Contact

- **Software & documentation:** Released under the [MIT License](LICENSE). Third-party benchmark datasets retain their original attribution and license terms.
- **Corresponding author:** Ganesh Bagler ([bagler@iiitd.ac.in](mailto:bagler@iiitd.ac.in)), Indraprastha Institute of Information Technology Delhi (IIIT-Delhi).
