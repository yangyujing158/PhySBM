# PhySBM

**A physics-constrained surrogate brain model for individualized whole-brain effective connectivity estimation**

## Overview

PhySBM is a physics-constrained surrogate brain model for individualized whole-brain effective connectivity (EC) estimation. It incorporates multivariate Ornstein–Uhlenbeck (MOU) dynamics into a neural network, combining explicit local self-decay with nonlinear inter-regional interactions to learn individual brain state evolution. Individualized whole-brain EC is subsequently estimated through virtual perturbations of the trained surrogate brain model.

This repository provides the core implementation of PhySBM.

## Data Availability

The datasets used in this study are available at:

- [Human Connectome Project — HCP S1200](https://www.humanconnectome.org/study/hcp-young-adult/document/1200-subjects-data-release)
- [Autism Brain Imaging Data Exchange II — ABIDE II](https://fcon_1000.projects.nitrc.org/indi/abide/abide_II.html)
- [Simulation datasets — San1–San9](https://bit.ly/datafeedbacks)

The original experimental datasets are not included in this repository. Users should obtain the data from the corresponding sources and prepare regional BOLD time series before running the model.

## Installation

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Each input file contains regional BOLD time series in a matrix of shape (time points, brain regions), stored as a NumPy array or whitespace-separated text file.

Run PhySBM for an individual subject:

```bash
python main.py --runs timeseries.npy --tr 0.72 --nodes 360 --output results
```

Replace the input filename and acquisition parameters with those of your own data. For subjects with multiple scans, provide the scan files separately after `--runs` in acquisition order. The output directory must be empty. Training and perturbation settings are defined in `config.py`.

The model estimates a directed EC matrix for each of five random seeds and generates the mean EC matrix and reliability-adjusted EC matrix. EC matrix rows represent source regions and columns represent target regions.

## Citation

If you use PhySBM in your research, please cite:

*A physics-constrained surrogate brain model for individualized whole-brain effective connectivity estimation.*

## Reproducibility

This repository provides the core EC estimation algorithm rather than the complete downstream experimental pipeline. End-to-end numerical equivalence with the original experiments has not yet been verified.
