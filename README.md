# QuantumML – Quantum Machine Learning for Thermoelectric Materials

This repository contains the Python implementation of classical and quantum machine learning methods for the classification of thermoelectric materials, associated with the preprint [arXiv:2611.37121](http://arxiv.org/abs/2611.37121).

## Methods

- Classical machine learning: Logistic Regression (LR) and XGBoost.
- Projected Quantum Features (PQF).
- Variational Quantum Classifier (VQC).
- Logistic-Regression-Anchored Variational Quantum Classifier (LRA-VQC).

The workflows include material-wise data splitting, SHAP-based feature selection, quantum data encoding, and model evaluation. Quantum circuits are implemented using Qiskit.

## Repository structure

- `thermo_qml/` – Core Python modules and quantum model implementations.
- `notebooks/` – Jupyter notebooks for running the experiments.
- `configs/` – YAML configuration files for each method.
- `requirements.txt` – Python dependencies.

## Getting started

Install the dependencies in a dedicated Python environment:

```bash
pip install -r requirements.txt
```

The requirements file includes Windows-specific dependencies; adapt it as needed for other platforms.

Place the dataset at `data/raw/full_dataset.xlsx` (not included in the repository archive). Run `notebooks/classical.ipynb` first to generate the material-wise data splits and the SHAP feature ranking. Then run `PQF.ipynb`, `VQC.ipynb`, or `LRA-VQC.ipynb` from the `notebooks/` directory, adjusting the corresponding YAML configuration as needed. For VQC, ensure that an optimizer (`cobyla` or `spsa`) is specified.

When enabled, experiment outputs are saved under `outputs/runs/`.

## Citation

If you use this repository in your research, please cite the associated preprint: [arXiv:2611.37121](http://arxiv.org/abs/2611.37121).
