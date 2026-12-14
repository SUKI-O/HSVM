# Hyperbolic SVM Relaxation

This repository contains the implementation of Euclidean, projected-gradient
(GD), semidefinite (SDP), and moment-relaxation classifiers for hyperbolic
support vector machines as described in the
[Yang et al. (2025)](https://pehlevan.seas.harvard.edu/sites/g/files/omnuum6471/files/2025-04/Yang_etal_TMLR_2025.pdf). The experiment code is located in `hsvm-relax/`.

For methodological details, see the
[Yang et al. (2025)](https://pehlevan.seas.harvard.edu/sites/g/files/omnuum6471/files/2025-04/Yang_etal_TMLR_2025.pdf).

## 1. Enter the experiment directory

The commands in this guide assume you are in the `HSVM` directory:

```bash
cd /path/to/HSVM
```

The relevant project layout is:

```text
HSVM/
├── README2.md
├── Tree_2_Further_Investigation_updated.ipynb
└── hsvm-relax/
    ├── commands/
    ├── data/
    ├── model/
    ├── result/
    ├── src/
    ├── config.toml
    └── requirements.txt
```
For relevant experiments under section 3.1, see `Tree_2_Further_Investigation_updated.ipynb`. The notebook is self-contained and can be run in a Jupyter environment. It generates visualizations and charts for the Tree 2 synthetic dataset from the Sheng Yang GitHub repository and contains the experiments for investigating the performance of PGD, SDP relaxation, and Sparse Moments Methods on the Tree 2 synthetic data set from the Sheng Yang github repository. Just Run all cells in the notebook and the visualizations and charts will output. 

## 2. Create and activate the environment
For other experiments, please follow the instructions below to create a virtual environment and install dependencies.  

Python 3.11 or newer is recommended; the commands below were tested with
Python 3.12. Create a virtual environment inside `hsvm-relax` and install the
dependencies:

```bash
python3 -m venv hsvm-relax/.venv
source hsvm-relax/.venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r hsvm-relax/requirements.txt
```

When returning to the project later, activate the environment from `HSVM` with:

```bash
source hsvm-relax/.venv/bin/activate
```

Use `deactivate` to leave the environment.

On Windows PowerShell, activation is:

```powershell
hsvm-relax\.venv\Scripts\Activate.ps1
```

## 3. Configure MOSEK

The optimization models use MOSEK as the backend solver. This is a commercial optimization software. Installing `requirements.txt` installs the
Python interface, but MOSEK also requires a valid license. Note that Academic users can
request a free license from the
[MOSEK academic license page](https://www.mosek.com/products/academic-licenses/).

Place the license in the location specified by MOSEK for your operating system
(commonly `~/mosek/mosek.lic`) and verify the installation:

```bash
python -c "import mosek; print(mosek.Env().getversion())"
```

## 4. Datasets and output directories

Real datasets should use the following layout:

```text
hsvm-relax/data/
├── krumsiek/
│   ├── X_lorentz.npy
│   └── y.npy
└── cifar/
    ├── X_lorentz.npy
    └── y.npy
```

`X_lorentz.npy` : a two-dimensional NumPy array with one sample per row.
`y.npy` : one class label per sample. Gaussian datasets are self-contained in the experiment code.

The default dirs are:

- data: `hsvm-relax/data/`
- saved models: `hsvm-relax/model/`
- metrics and result tables: `hsvm-relax/result/`

Experiment tags and their default paths are defined in
`hsvm-relax/config.toml`. The Bash runner can override them with `--data-dir`,
`--model-dir`, and `--result-dir`.

## 5. Run experiments

The configurable runner is `hsvm-relax/commands/run_experiment.sh`. From the
`HSVM` directory, view all options with:

```bash
hsvm-relax/commands/run_experiment.sh --help
```

```bash
hsvm-relax/commands/run_experiment.sh train \
  --python hsvm-relax/.venv/bin/python \
  --data gaussian
```

### Train models

Train the primary models on an existing available dataset:

```bash
hsvm-relax/commands/run_experiment.sh train \
  --data krumsiek \
  --models euclidean,gd,sdp,moment \
  --seeds 0 \
  --folds 5 \
  --C 10 \
  --multi-class ovr \
  --data-dir hsvm-relax/data \
  --model-dir hsvm-relax/model/krumsiek_experiment \
  --result-dir hsvm-relax/result/krumsiek_experiment \
  --dump
```

Training options include:

- `--data`: `gaussian` or a directory name below `--data-dir`
- `--models`: comma-separated subset of
  `euclidean,gd,sdp,moment,sdp_1,sdp_inf`
- `--seeds`: comma-separated random seeds
- `--folds`: number of cross-validation folds
- `--C`: penalty strength
- `--multi-class`: `ovr` or `ovo`
- `--lr`: GD learning rate
- `--kappa`: moment-relaxation order
- `--rho`: uncertainty radius for `sdp_1` and `sdp_inf`
- `--dump`: save fitted model parameters
- `--refine`: run local refinement for supported models
- `--verbose`: print MOSEK solver output

### Gaussian model comparison

The following command generates Gaussian data and evaluates each model over
three random seeds:

```bash
hsvm-relax/commands/run_experiment.sh train \
  --data gaussian \
  --models euclidean,gd,sdp,moment \
  --seeds 1,2,3 \
  --N 100 \
  --dim 2 \
  --K 5 \
  --scale 1.0 \
  --C 10 \
  --kappa 2 \
  --tag gaussian \
  --model-dir hsvm-relax/model/gaussian \
  --result-dir hsvm-relax/result/gaussian \
  --dump
```

The Gaussian-specific parameters are:

- `--N`: samples per class
- `--dim`: intrinsic Gaussian dimension
- `--K`: number of classes
- `--scale`: Gaussian standard deviation

### Robust SDP experiment

```bash
hsvm-relax/commands/run_experiment.sh train \
  --data gaussian \
  --models sdp_1,sdp_inf \
  --seeds 1,2,3 \
  --N 200 --dim 2 --K 3 --scale 0.7 \
  --C 1 --rho 0.01 --multi-class ovo \
  --model-dir hsvm-relax/model/gaussian_robust \
  --result-dir hsvm-relax/result/gaussian_robust
```

### Moment-order sweep

This experiment evaluates multiple moment orders and training fractions on the
same saved Gaussian dataset and fixed stratified folds:

```bash
hsvm-relax/commands/run_experiment.sh moment-sweep \
  --orders 2,3 \
  --fractions 0.25,0.5,1.0 \
  --folds 5 \
  --N 100 --dim 2 --K 2 --scale 1.0 \
  --seed 0 --C 10 \
  --data-dir hsvm-relax/data \
  --output-dir hsvm-relax/result/gaussian_moment_sweep \
  --regenerate
```

`--regenerate` replaces the existing Gaussian arrays with data generated from
the supplied parameters. 
Output files are written to:

```text
hsvm-relax/result/gaussian_moment_sweep/
├── moment_sweep.csv
├── moment_sweep.md
└── settings.json
```

Note: Higher-order moment relaxations can require substantially more time and memory. (may take hours even for small datasets).

```bash
hsvm-relax/commands/run_experiment.sh moment-sweep \
  --orders 2 --fractions 1 \
  --folds 2 --N 10 --dim 2 --K 2 \
  --data-dir /tmp/hsvm_smoke_data \
  --model-dir /tmp/hsvm_smoke_model \
  --result-dir /tmp/hsvm_smoke_result \
  --output-dir /tmp/hsvm_smoke_result/moment_sweep \
  --regenerate
```

Run `python src/train.py --help` from `hsvm-relax/` for its complete argument
list. 

## Citation

If you use this code, please cite:

```bibtex
@article{yang2024convex,
  title={Convex Relaxation for Solving Large-Margin Classifiers in Hyperbolic Space},
  author={Yang, Sheng and Liu, Peihan and Pehlevan, Cengiz},
  journal={arXiv preprint arXiv:2405.17198},
  year={2025}
}
```
