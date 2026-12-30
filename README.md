# robust-gp-bnn-outliers-full-predictive

Robust Bayesian regression: synthetic example (variant with the predictive of y for the NLPD)

> **Difference from [robust-gp-bnn-outliers](https://github.com/juliangilg/robust-gp-bnn-outliers):** every GP and
> BNN uses the **predictive of y** (noise included) for the NLPD, instead of the latent predictive of f. For the
> Gaussian-uniform models it is the predictive of the Gaussian (inlier) component only, without π and the
> uniform, the same component as the point prediction. Data, models, training, point
> predictions (hence MSE and MAE), uncertainty bands and XGBoost are identical. See *Predictive of y* below.

Comparison of robust likelihoods in **Gaussian processes (GPs)** and **Bayesian neural networks (BNNs)** on a 1D
synthetic example with outliers, with XGBoost as a baseline.

The four likelihoods, for both GPs and BNNs:

| Likelihood | Noise |
|---|---|
| Gaussian | ε ~ N(0, σ²) |
| Laplace | ε ~ Laplace(0, b) |
| Student-t | ε ~ s·T(ν), ν learned |
| Gaussian-uniform (GU) | mixture π(x)·N(f(x), σ²) + (1 − π(x))·U(y_min, y_max), where π(x) = P(inlier \| x) is modelled by a second GP (or a second network output) |

## Data

Scenario 7 of the 1D synthetic example of Park et al. (2022), *Robust Gaussian process regression with a bias
model*, Pattern Recognition 124, 108444:

- f(x) = 0.3 + 0.4x + 0.5·sin(2.7x) + 1.1/(1 + x²), with x ~ U(−3, 3)
- 300 training points with noise ε ~ (1 − q)·N(0, σ²) + q·N(±μo, σ²), with q = 0.2, μo = 5 and σ² = μo/12.
  The sign of each outlier is + or − with probability 1/2.
- 1000 noise-free test points (y = f).
- One replicate. The data are generated with a fixed seed in `common.generate_data()`, so there are no data files.

## Contents

```
├── 01-gp.ipynb         GPs with the 4 likelihoods
├── 02-bnn.ipynb        BNNs with the 4 likelihoods
├── 03-xgboost.ipynb    XGBoost (Optuna with cross-validation on the training set)
├── gp.py               GP model (GPyTorch)
├── bnn.py              BNN model (Pyro)
├── common.py           data, metrics, and export of the TikZ figure and the table
└── results/            what the notebooks produce
```

Each notebook fits each model in its own cell and shows its metrics on the noise-free test set (MSE, MAE, R² and
NLPD with the predictive of y) and a quick view of the fit. At the end it exports to `results/`:

- `fits-all.tex`: single figure with every model: GPs in the left column, BNNs in the right one (one row per
  likelihood) and XGBoost at the bottom.
- `metrics-table.tex`: single table with every model run so far (MSE, MAE, R² and NLPD).
- `document.tex`: document with the single table and the single figure. It is compiled to `document.pdf` if `pdflatex`
  is available.
- The `.dat` files read by the figures and `metrics-<family>.csv`.

The figures do not embed data: they load the `.dat` files in `results/`. To use them in another document you need
`pgfplots` (compat 1.18) with the `fillbetween` and `groupplots` libraries, and `amsmath`. If you move them to
another folder, define `\newcommand{\demopath}{<folder with the .dat files>}`.

## How to reproduce

```bash
git clone https://github.com/juliangilg/robust-gp-bnn-outliers-full-predictive.git
cd robust-gp-bnn-outliers-full-predictive
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Run the three notebooks, in any order. The single figure needs the results of the three notebooks, so the document is complete
once all three have been run. Approximate CPU times: GP ~1 min, BNN ~4 min (4 models × 3 seeds) and XGBoost
~2 min.

In Google Colab, uncomment the first cell of each notebook to clone the repository and install the dependencies.

**macOS:** XGBoost and PyTorch cannot share the same process (OpenMP clash: the process crashes with a
segmentation fault or PyTorch hangs). That is why XGBoost has its own notebook. Do not run the models from
`gp.py` or `bnn.py` in the same kernel as XGBoost.

## Model details

- **GP** (`gp.py`): variational GP (SVGP) with all training points as fixed inducing points, RBF kernel with a
  constant mean and 500 Adam iterations (lr 0.05). The lengthscale starts at 0.05 (on standardised X) and is then
  learned. With GPyTorch's default start (0.693), Laplace and Student-t fall into an over-smooth local optimum,
  which also has a lower ELBO. In the GU model, f and g are two independent GPs and the expected term of the ELBO
  is computed with 2D Gauss-Hermite quadrature.
- **BNN** (`bnn.py`): 1-64-32 tanh MLP with a low-rank Gaussian guide (rank 10). It is trained with 5000
  ClippedAdam steps and a tempered posterior (β = 0.01). Each model is fitted with 3 seeds and the one with the
  lowest final loss (−ELBO) is kept. With a single seed, the GU model can fall into the optimum where a wide σ
  absorbs the outliers.
- **Predictive of y** (method `logpdf` in `gp.py` and `bnn.py`). The NLPD is
  −log p(f(x\*) | x\*) under the predictive of y, evaluated at the true f because the test set is noise-free; it
  is the same quantity for every model, so the column is comparable across the table.
  - GP Gaussian: N(y; μ_f, s_f² + σ²). GP Laplace and Student-t: ∫ p_ε(y − f) N(f; μ_f, s_f²) df by 1D
    Gauss-Hermite quadrature.
  - GP Gaussian-uniform: only the Gaussian (inlier) component, N(y; μ_f, s_f² + σ²); π and the uniform are left
    out, so the NLPD scores the same component as the point prediction (the test set has no outliers).
  - BNN: the average over the weight samples, (1/S) Σ_s p(y | f_s, σ_s); for the GU model, p is the inlier
    component N(y; f_s, σ_s²) only.
  - Band: ±2σ of the latent posterior of f (noise excluded), as in the original repository.
  - Point prediction: the mean of f (for the Gaussian-uniform models, of the inlier component), as in the original
    repository.
- **XGBoost**: Optuna (TPE, 100 trials) minimising the mean MSE of a 5-fold CV on the training set only. It is
  then refitted on the whole training set.
