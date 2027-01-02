<div align="center">

# FLIGHT: Fly-Connectome Inhibition-Gated Heterogeneous Timescale Networks

**Compiling the Adult *Drosophila* Whole-Brain (`FlyWire v783`) and Retinotopic Optic-Lobe (`FlyVis`) Connectomes into a Differentiable Multi-Domain & Continual Learning Substrate**

[![Connectome](https://img.shields.io/badge/FlyWire_v783-139%2C248_Neurons_%7C_54.49M_Synapses-0f766e)](https://doi.org/10.5281/zenodo.10676866)
[![Optic Lobe](https://img.shields.io/badge/FlyVis-65_Cell_Types_%7C_8%2C087.25_Col_Synapses-0284c7)](https://github.com/TuragaLab/flyvis)
[![Artifact](https://img.shields.io/badge/Reproducibility-Anonymous_Artifact-7c3aed)](https://github.com/flight-anon-2027/FLIGHT)

</div>

<p align="center">
  <img src="assets/flight_framework.png" width="100%" alt="FLIGHT Biophysical Connectome Framework Architecture" />
</p>

---

## Overview

Directly embedding empirical connectome adjacency matrices as unsigned, uniform-timescale neural network masks triggers **topological null collapse**: on delayed multi-step reasoning, unsigned homogeneous connectome RNNs actively underperform degree-preserving Maslov–Sneppen random rewirings of the exact same biological graph (`11.46%` vs. `31.48% ± 13.35%`, **`-20.03 pp`**, twentieth of twenty-one graphs), while pure optic-lobe models lack central working-memory circuits for sequential streams and replay-free continual learning.

**FLIGHT** (**FL**y-Connectome **I**nhibition-**G**ated **H**eterogeneous **T**imescale Networks) resolves this collapse by deterministically compiling **FlyWire v783** (`139,248` proofread neurons, `54,492,922` synapses $\to$ `N = 384` mesoscale populations covering `23,343` central and sensory projection neurons across `9,762` directed edges, `6.62%` wiring density, and `3,680,323` synapses) jointly with the **65-cell-type FlyVis** retinotopic column connectome (`8,087.25` synapses/column) through three coupled biophysical operators:

1. **Dale-Signed Conductance Compiler (`DSCC`, `flight/connectome/compiler.py`)**: Compiles synapse counts via power-law dendritic compression ($\gamma_s = 0.45$) and proximal/distal row-$L_2$ normalization ($w_{\text{inter}}=0.85, w_{\text{intra}}=0.55$) alongside Eckstein electron-microscopy neurotransmitter polarities (`+1` ACh / non-inhibitory DA/5-HT; `-1` GABA / Glut) and resting-leak presynaptic glutamatergic divisive shunting. Proves $2^N$ sign-gauge breaking, single-neurotransmitter column-sign operator disjointness (**Proposition 3.1**), and a $>26\sigma$ boost in positive-orthant surrogate non-normal E/I transient amplification (**Proposition 3.2**, $G_{\max}=5.50\times$ vs. $1.00\times$ unsigned; full proofs in [`FLIGHT_Technical_Report.pdf`](FLIGHT_Technical_Report.pdf)).
2. **Heterogeneous Multi-Timescale Dynamics (`HMTD`, `flight/modules/dynamics.py`)**: Couples a 65-cell-type Weber–Fechner R1–R8 FlyVis stem to four neuropil-stratified leak compartments: fast Optic/Sensory Afferents ($\bar{\alpha}_0=0.7583$), medium Central Complex ring attractors ($\bar{\alpha}_1=0.3103$), slow Mushroom Body Kenyon Cells ($\bar{\alpha}_2=0.0748$) regulated by global GABAergic anterior paired lateral (APL) $12\%$ $k$-winner-take-all sparse inhibition, and premotor Descending Outputs ($\bar{\alpha}_3=0.4772$).
3. **Dopaminergic Three-Factor Eligibility Plasticity (`DTEP`, `flight/modules/plasticity.py`)**: Routes innate 2D visual features via a parallel $\text{VPN}\to\text{LH}$ projection while modulating associative $\text{KC}\to\text{MBON}$ compartments ($M=64$ across lobes $[\gamma], [\alpha'\beta'], [\alpha\beta]$) through protocerebral anterior medial and posterior lateral 1 (PAM/PPL1) dopaminergic surprise signals ($\boldsymbol{\delta}_{\text{DA}}$) and zero-replay zonal homeostatic cosine consolidation.

---

## Quickstart: Pure-CPU Artifact Verification (`< 25s`)

Clone the anonymous repository and execute the standalone pure-CPU verification suite (requires no GPU and no external dataset downloads):

```bash
git clone https://github.com/flight-anon-2027/FLIGHT
cd FLIGHT
pip install -r requirements.txt
python verify_artifact.py
```

`verify_artifact.py` deterministically verifies:
1. **Unit & Theoretical Invariants (`tests/test_flight.py`)**: DSCC Dale column-sign constraints, Maslov–Sneppen degree & presynaptic-weight preservation, forward/backward passes across `FLIGHTNetwork` and all 9 baseline architectures, `LesionConfig` 100% full-pathway dropout, and surrogate Jacobian numerical-abscissa amplification.
2. **Compiled FlyWire v783 + FlyVis Substrate & Live Checkpoint Lesions**: Asserts `N = 384` nodes, `9,762` directed edges, `272` excitatory / `112` inhibitory polarities, `G_max = 5.50x > 1.00x` unsigned on `data/connectome/compiled_flywire_v783_flyvis.npz`, and executes live CPU inference + zero-retraining virtual 100% Kenyon-Cell ablation across `results/checkpoints/e1_seed0_FLIGHT.pt`, `e1_seed0_ConnectomeX.pt`, and `e5_seed0_FLIGHT.pt`.
3. **Evaluation Ledger Consistency (`Suites E1–E8`)**: Cross-checks every reported benchmark, ablation, continual trajectory, and diagnostic statistic in `results/*.json` alongside `configs/flight_biophysical_defaults.yaml` and `FLIGHT_Technical_Report.pdf`.
4. **SHA-256 Integrity & Artifact Hygiene**: Validates every entry in `SHA256SUMS.txt`, checks clean PDF metadata and portable relative paths, and confirms `py_compile` syntax cleanliness across all Python modules.

---

## Quantitative Benchmark Summary (`Suites E1–E6`, 3 Independent Runs, Mean ± SD)

<p align="center">
  <img src="assets/fig1_teaser.png" width="48%" alt="21-Graph Topological Collapse Reversal & Cross-Domain Profile" />
  <img src="assets/fig3_topology_spectrum.png" width="49%" alt="Non-Normal E/I Surrogate Spectrum & Phase Transitions" />
</p>

| Whole-Brain Connectome & Reference Architectures | Params | CIFAR-10 (`E1`) | CIFAR-10-C (`E2`, 75 cond.) | CIFAR-10-C Ret. (%) | PathMNIST (`E3` Acc / AUROC) | PneumoniaMNIST (`E3` AUROC) | psMNIST (`E4`, 49-step) | Grounded-FlyComp (`E5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ConnectomeX` | 225K | 41.17 ± 1.17 | 27.49 ± 0.35 | 66.83 | 76.30 / 96.05 | 94.01 ± 0.36 | 83.13 ± 0.38 | 50.17 ± 31.10 |
| `MaleCNS-Unsigned` | 116K | 44.33 ± 1.10 | 28.85 ± 0.56 | 65.08 | 77.50 / 96.42 | 94.85 ± 0.38 | 80.48 ± 1.73 | 41.32 ± 33.87 |
| `FlyGM-GNN` | 319K | 44.77 ± 3.67 | 29.79 ± 2.36 | 66.55 | 73.65 / 93.99 | 94.64 ± 0.61 | 84.33 ± 0.97 | 34.03 ± 11.43 |
| **`FLIGHT (Ours)`** | **436K** | **53.93 ± 2.21** | **37.72 ± 0.69** | **70.03** | **82.36 / 97.41** | **95.75 ± 0.66** | **86.47 ± 0.23** | **63.02 ± 28.36** |
| *`CfC-Liquid` (Non-Connectome)* | 562K | *38.63 ± 1.98* | *25.33 ± 0.88* | *65.64* | *75.65 / 94.92* | *95.25 ± 0.44* | *87.38 ± 0.55* | *2.60 ± 2.90* |
| *`LIF-SNN` (Non-Connectome)* | 295K | *42.27 ± 1.93* | *28.28 ± 1.00* | *66.92* | *75.50 / 95.89* | *94.65 ± 0.49* | *82.18 ± 0.68* | *32.81 ± 29.04* |
| *`ResNet-Compact / GRU` (Dense)* | 338K | *60.63 ± 0.67* | *38.73 ± 0.17* | *63.88* | *77.49 / 95.62* | *94.56 ± 0.99* | *90.37 ± 0.95* | *100.00 ± 0.00* |
| *`ViT-Compact / Transf.` (Dense)* | 237K | *42.23 ± 0.75* | *32.72 ± 0.42* | *77.48* | *73.68 / 95.76* | *94.97 ± 0.30* | *90.48 ± 0.06* | *100.00 ± 0.00* |

*(Complete domain-scoped `FlyVis-DMN` and `BioESN` comparisons, 15-corruption `CIFAR-10-C` breakdowns, 11-method `Split-CIFAR-10` continual trajectories, formal proofs of Propositions 3.1–3.2, and all five boundary-regime analyses are provided in [`FLIGHT_Technical_Report.pdf`](FLIGHT_Technical_Report.pdf).)*

<p align="center">
  <img src="assets/fig4_ood_and_efficiency.png" width="48%" alt="Procedural CIFAR-10-C OOD & Low-Data Scaling" />
  <img src="assets/fig5_lesions_cka_qualitative.png" width="49%" alt="Virtual Neurogenetics Lesions, Fault Tolerance, CKA & Qualitative Cases" />
</p>

---

## Full End-to-End Reproduction & Interactive Neurogenetics Explorer

### 1. Interactive Virtual Neurogenetics Explorer
- **Standalone Offline HTML5 UI**: Open [`docs/index.html`](docs/index.html) directly in any web browser to explore the 72-hub / 200-tract empirical FlyWire sub-circuit, inspect zero-retraining virtual neurogenetic double dissociation, and compare the 21-graph Maslov–Sneppen topological ensemble.
- **Live FastAPI + PyTorch Lesion Server**:
  ```bash
  uvicorn demo.server:app --host 127.0.0.1 --port 8765
  ```
  Connects [`docs/index.html`](docs/index.html) to `/api/health` and `/api/lesion` for real-time forward passes over converged `FLIGHT` and `ConnectomeX` checkpoints in `results/checkpoints/`.

### 2. Re-compile Raw Connectomes & Re-run Suites `E1–E8`
```bash
# Optional: download raw FlyWire v783 tables from Zenodo (10.5281/zenodo.10676866)
# and re-compile data/connectome/compiled_flywire_v783_flyvis.npz
python scripts/download_connectome.py
python scripts/compile_connectome.py

# Run multi-run benchmark & virtual neurogenetics suites (E1-E8) and regenerate vector figures
python scripts/run_all_experiments.py --suite all
python scripts/generate_figures.py
```
Benchmark datasets (`CIFAR-10`, `MNIST`, and `MedMNIST v2`) download automatically via `torchvision` and `medmnist` on first training execution; procedural `CIFAR-10-C` (15 corruptions $\times$ 5 severities = 75 OOD conditions) and `Grounded-FlyComp` are generated deterministically in-memory via `flight/benchmarks/`.

---

## Repository Structure

```text
FLIGHT-Anonymous-Artifact/
├── FLIGHT_Technical_Report.pdf            # Formal proofs (Props 3.1-3.2), protocols, & extended tables
├── verify_artifact.py                     # Pure-CPU (<25s) unit, connectome, checkpoint, & SHA-256 verifier
├── SHA256SUMS.txt                         # Cryptographic SHA-256 manifest of all repository files
├── configs/
│   └── flight_biophysical_defaults.yaml   # Frozen DSCC, HMTD, DTEP, & AdamW hyperparameters
├── data/connectome/
│   ├── compiled_flywire_v783_flyvis.npz   # Compiled N=384 FlyWire v783 + 65-type FlyVis + 20 rewires
│   └── connectome_metadata.json           # Cell-type, polarity, & structural motif metadata
├── flight/
│   ├── connectome/                        # DSCC compiler, FlyWire/FlyVis loader, & Maslov-Sneppen nulls
│   ├── modules/                           # HMTD multi-timescale dynamics, DTEP plasticity, & FLIGHTNetwork
│   ├── baselines/                         # ConnectomeX, FlyVis-DMN, MaleCNS-Unsigned, FlyGM, CfC, LIF, BioESN, ResNet, ViT
│   ├── benchmarks/                        # CIFAR-10 and CIFAR-10-C, MedMNIST, sCIFAR/psMNIST, FlyComp, Split-CIFAR-10
│   └── analysis/metrics.py                # Classification, mCE, continual, CKA, & bootstrap metrics
├── results/
│   ├── *.json                             # Verified 3-run metrics & diagnostics across Suites E1-E8
│   └── checkpoints/                       # Primary converged PyTorch weights for virtual lesion verification
├── demo/server.py                         # Live FastAPI + PyTorch virtual neurogenetics API
├── docs/index.html                        # Standalone HTML5 interactive connectome explorer
├── scripts/                               # Connectome download/compilation, E1-E8 runner, & figure generator
├── tests/test_flight.py                   # Unit & theoretical invariance test suite
└── assets/                                # Framework architecture diagram & publication figures
```

---

## License

Released under the MIT License (`LICENSE`). Empirical connectome tables derive from FlyWire v783 (`CC-BY 4.0`, Zenodo `10.5281/zenodo.10676866`) and FlyVis (`MIT` / `CC-BY 4.0`).
