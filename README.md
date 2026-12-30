# EpICL

EpICL is a tabular foundation model for regression that predicts a **posterior over P(Y | X)**, the law of the label
given the features. From your training rows, it does not return one estimate of this law but a distribution over what
the law can be. It needs no training and no tuning: it reads your training rows and predicts the test rows in one
forward pass. The posterior gives what one law per row cannot:

- a **joint** predictive law over all the test rows, not one law per row: you can draw them together, and ask
  questions about sums, averages, differences or whole curves;
- the split of each row's uncertainty into its **epistemic** part (what more data would remove) and its
  **aleatoric** part (the noise that stays).

Paper: *EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference*
([arXiv:2612.04473](https://arxiv.org/abs/2612.04473)).
Weights: [PotoSacho/epicl](https://huggingface.co/PotoSacho/epicl) on the Hugging Face Hub.

## Install

```bash
pip install epicl
```

Python 3.11 or later and PyTorch 2.6 or later. The weights of the model you pick are downloaded from the Hugging Face
Hub at the first `fit` (1 GB for a large model, 0.13 GB for a small one). A GPU is used when there is one.

## Quickstart

```python
from epicl import EpICLRegressor

model = EpICLRegressor().fit(X_train, y_train)                  # no training: the rows are only stored

mean = model.predict(X_test)                                    # E[y | x]
lo, hi = model.predict_interval(X_test, coverage=0.9)           # where a new label will fall
f_lo, f_hi = model.predict_mean_interval(X_test, coverage=0.9)  # where E[y | x] itself lies
sigma_e = model.predict_epistemic(X_test)                       # uncertainty on the function: shrinks with more rows
sigma_a = model.predict_aleatoric(X_test)                       # noise of the labels: stays
draws = model.sample_joint(X_test, n_samples=1000)              # (1000, len(X_test)) joint draws of the labels
```

`X` is a NumPy array or a pandas DataFrame. Categorical columns (strings, categories, booleans) and missing values
(`NaN`, `None`) are handled as they are: no encoding and no imputation is needed.

## Models

Three classes, with the same parameters and methods:

| Class | Marginal law of each row | Dependence between rows and split |
|---|---|---|
| `EpICLRegressor` | EpICL's own | EpICL |
| `KumoEpiRegressor` | [Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular)'s | EpICL, through a copula |
| `EpiCopulaRegressor` | any other model's, unchanged | EpICL, through a copula |

`KumoEpiRegressor` (the paper's KumoL-Epi) gives the mean, quantiles and intervals of Kumo-Tabular, and adds the joint
law and the split to them. Use it when the accuracy of each row's prediction matters most, in particular with large
training sets. The trunk runs once: Kumo-Tabular's own last layers and quantile head read it next to EpICL's.
`shared_trunk=False` runs Kumo-Tabular whole a second time, with its own preprocessing of the table. It gives exactly
the predictions of the Kumo-Tabular package and takes about one and a half times as long.

`KumoEpiRegressor(amortised=True)` is the amortised copula, trained after the paper: its training details will be
disclosed in a new version of the paper. Its head was trained on Kumo-Tabular's frozen marginals to output the law of
the ranks at the test rows directly, instead of a process conditioned on the training rows. Each estimator runs the
network once, fed exactly as Kumo-Tabular feeds it, so the mean, quantiles and intervals are those of the
Kumo-Tabular package for the same estimators. No covariance of the training rows is factorised: the cost is one pass
of the network per estimator, as for Kumo-Tabular itself. It comes in both sizes, without a latent variant.

```python
from epicl import KumoEpiRegressor

model = KumoEpiRegressor(amortised=True).fit(X_train, y_train)
```

`EpiCopulaRegressor(marginals=model)` does the same for any other model. The model only has to give quantiles: an
object with `predict_quantiles(X, alphas)`, or a function `f(X, alphas)`, returning an array of shape
`(len(X), len(alphas))`. `fit` also fits it when it has a `fit` method (pass `fit_marginals=False` for a model that is
already trained), and `n_quantiles` (999 by default) sets how many quantiles are asked. EpICL knows the rows given to
`fit` and nothing else: with a marginal model trained on many more rows, it overstates the epistemic part.

```python
from epicl import EpiCopulaRegressor

model = EpiCopulaRegressor(marginals=my_model).fit(X_train, y_train)     # my_model.predict_quantiles(X, alphas)
draws = model.sample_joint(X_test, n_samples=1000)                       # my_model's marginals, EpICL's dependence
```

Each class comes in four variants:

| | `size="large"` (default) | `size="small"` |
|---|---|---|
| `latent=False` (default) | EpICL L, the paper's main model | EpICL S, lighter and faster |
| `latent=True` | EpICL-Lat L | EpICL-Lat S |

The latent models mix several processes, one per draw of a latent variable (`n_draws`, 32 by default), each weighted
by how well it explains the training rows. They take longer.

`n_estimators` ensembles the model as Kumo-Tabular does: each estimator sees the table through a different
preprocessing, and their predictive laws are averaged. The default is 16 for a large model and 8 for a small one.
`n_estimators=1` runs the raw table once and is the fastest; the paper reports 1 and 16.

## What you can ask

| Method | Returns |
|---|---|
| **Each row** | |
| `predict(X)` | the predictive mean |
| `predict_std(X)` | the total predictive standard deviation σ_t |
| `predict_quantiles(X, alphas)` | quantiles of the label, shape `(len(X), len(alphas))` |
| `predict_interval(X, coverage)` | the central interval `(lower, upper)` for a new label |
| **The split** | |
| `predict_epistemic(X)` | σ_e: the uncertainty on the function E[y \| x] |
| `predict_aleatoric(X)` | σ_a: the noise, with σ_e² + σ_a² = σ_t² |
| `predict_mean_quantiles(X, alphas)` | quantiles of the posterior of E[y \| x], shape `(len(X), len(alphas))` |
| `predict_mean_interval(X, coverage)` | the central credible interval `(lower, upper)` of E[y \| x] itself |
| **Several rows together** | |
| `sample_joint(X, n_samples)` | joint draws of the labels of all the rows; with `noise=False`, joint draws of the function E[y \| x] |
| `predict_cov(X)` | the covariance between the rows; with `noise=False`, the covariance of the function alone |
| `predict_copula(X)` | the t copula between the rows, in closed form: its correlation matrix and degrees of freedom, per estimator (not for the latent models) |
| **Scoring against labels** | |
| `predict_logpdf(X, y)` | the log-density of each label under its row's law |
| `predict_cdf(X, y)` | P(Y ≤ y) for each row (uniform when the model is calibrated) |
| `joint_logpdf(X, y)` | the log-density of all the labels at once, under the joint law |

The methods of the third group, and `joint_logpdf`, build a covariance between all the rows they are given, for every
estimator and latent draw (`n_estimators` × `n_draws` × rows² × 8 bytes): a few thousand rows for a plain model, about a
thousand for a latent one at the defaults (4 GB with a large latent model).

## Applications

Start with [Getting started](https://github.com/ElSacho/EpICL/blob/main/applications/00_getting_started.ipynb): a tour
of the three classes, of the latent models and of the main methods on one small problem.

The other notebooks of [`applications/`](https://github.com/ElSacho/EpICL/tree/main/applications) show what the joint
law and the split are for. Each one runs on a one-dimensional synthetic problem, so that everything can be plotted.

| Notebook | Question | Uses |
|---|---|---|
| [Batch active learning](https://github.com/ElSacho/EpICL/blob/main/applications/01_active_learning.ipynb) | Which rows should be labelled next? | `predict_cov`, `predict_aleatoric` |
| [Aggregates](https://github.com/ElSacho/EpICL/blob/main/applications/02_aggregates.ipynb) | How uncertain is the sum or the mean of many outcomes? | `sample_joint` |
| [Treatment effects](https://github.com/ElSacho/EpICL/blob/main/applications/03_treatment_effects.ipynb) | An interval for the average treatment effect, with an S-learner and a T-learner | `sample_joint(noise=False)` |
| [Bayes risk](https://github.com/ElSacho/EpICL/blob/main/applications/04_bayes_risk.ipynb) | How small can the error get on this table? | `predict_aleatoric`, `predict_epistemic` |
| [Out-of-distribution queries](https://github.com/ElSacho/EpICL/blob/main/applications/05_out_of_distribution.ipynb) | Is this query unlike the training rows? | `predict_epistemic` |
| [Functionals of P(Y \| x)](https://github.com/ElSacho/EpICL/blob/main/applications/06_functionals.ipynb) | A credible interval for E[y \| x] and for any quantity computed from it | `predict_mean_interval`, `sample_joint(noise=False)` |
| [Classification](https://github.com/ElSacho/EpICL/blob/main/applications/07_classification.ipynb) | How many positives in a group of rows? A joint law for class labels, from any classifier's probabilities | `sample_joint`, `predict_copula` |

## Parameters

| Parameter | Default | |
|---|---|---|
| `size` | `"large"` | the trunk, Kumo-Tabular L or S |
| `latent` | `False` | the latent model, a mixture over a latent variable |
| `n_estimators` | 16 (large), 8 (small) | the ensemble over preprocessed views of the table |
| `n_draws` | 32 | latent models: the draws of the latent variable |
| `rff` | `None` | random Fourier features, for large training sets (below) |
| `kv_cache` | `False` | run the training rows once, at `fit`: later predictions run the test rows only |
| `jitter` | the training one | added to every covariance the model factorises; keep the default |
| `device` | CUDA if available | |
| `weights` | the release | a local folder or a Hugging Face repository (or the environment variable `EPICL_WEIGHTS`) |
| `random_state` | 0 | seeds the estimators' views, the latent draws and `sample_joint` |
| `n_jobs` | `None` | CPU threads |
| `verbose` | `False` | print the progress |
| `query_batch_size` | 1024 | test rows per forward pass |

The parameters take effect at `fit`. `EpiCopulaRegressor` adds `marginals`, `fit_marginals` and `n_quantiles`.
`KumoEpiRegressor` adds `shared_trunk` (`True` by default): Kumo-Tabular's marginals are read off EpICL's pass of the
trunk, so the network runs once and `kv_cache` covers the marginals too. `False` runs Kumo-Tabular whole a second time.
It also adds `amortised` (`False` by default), the amortised copula: `latent`, `rff` and `shared_trunk` do not apply
to it.

## Large training sets

Conditioning on n training rows is exact by default: O(n³) time and O(n²) memory, fine up to about 10 000 rows, or
20 000 with 24 GB of GPU memory. Beyond, `rff` reads the kernel through that many random Fourier features, which makes
the memory linear in n:

```python
model = EpICLRegressor(rff=4096).fit(X_train, y_train)
```

The models were trained and evaluated with the exact kernel. Against it, on a synthetic table of 2 000 to 20 000
training rows, 4096 features move the mean by about 0.01 predictive standard deviations and keep σ_e within 1%; 1024
features move it by 0.02 and lower σ_e by up to 4%. The approximation biases the epistemic part downwards far from the
training rows, more so with fewer features.

`KumoEpiRegressor(amortised=True)` needs no `rff`: it conditions on nothing after the network, so it has no O(n³)
step and no O(n²) matrix. Its head was trained on up to 60 000 training rows.

## Missing values

A missing cell of `X` is left to the network, which treats it as Kumo-Tabular does: it reads the mean of the column
over the training rows, plus a learned missingness embedding. A query with a missing cell gets a wider law rather than
a wrong one. The labels `y` must be observed.

## How it works

EpICL keeps the trunk of Kumo-Tabular (NVIDIA) frozen and retrains a copy of its last two in-context layers to output
a Student-t process over the test rows, conditioned exactly on the training rows, in a space warped row by row so that
the marginals can be skewed or heavy-tailed. The process gives the dependence between rows, and the share of each
row's variance that belongs to the function gives σ_e and σ_a, by the law of total variance. The latent models add a
latent variable to the input of the retrained layers: fixed draws of it give as many processes, mixed by their evidence
on the training rows. `KumoEpiRegressor` keeps the ranks of EpICL's joint law (its copula) and reads each row's value
off Kumo-Tabular's own marginal, which Kumo-Tabular's last layers compute from the same pass of the trunk.
`EpiCopulaRegressor` does the same with the marginals of any other model. The amortised copula skips the conditioning:
a copy of Kumo-Tabular's last two layers, trained on the copula's likelihood with Kumo-Tabular's marginals frozen,
outputs at the test rows the function's covariance, the noise and the degrees of freedom of a t copula.

## Reproducibility

- `random_state` (default 0) seeds everything random: the estimators' views of the table, the latent draws and
  `sample_joint`. The same value gives the same predictions; 0 gives the paper's models.
- EpICL's views are drawn on the CPU, so `EpICLRegressor` predicts the same on CPU and GPU up to float rounding.
  With `shared_trunk=False`, Kumo-Tabular draws its own estimators on the model's device, so the marginals of
  `KumoEpiRegressor` then differ between CPU and GPU as they would between two values of `random_state`: by about
  0.02 predictive standard deviations on the mean with 8 estimators.
- A row's marginal law depends on the training rows and on that row alone: the predictions do not change with
  `query_batch_size` or with the rows passed together, up to the float32 rounding of the network (a few 1e-6 of
  the labels' standard deviation on the mean).
- The amortised copula reads its degrees of freedom off the block of test rows, so its split and its joint law move
  slightly with `query_batch_size` and with the rows passed together. Its marginals do not.

## Weights and licences

The code is under the BSD 3-Clause License. It includes a modified copy of NVIDIA's structured-data-models (Apache
License 2.0) in `src/epicl/_sdm/`: see `THIRD_PARTY_NOTICES.md`. The weights contain NVIDIA's Kumo-Tabular S and L
weights (OpenMDW License 1.1), stored unchanged next to EpICL's retrained parts, and are distributed under the same
licence. A local copy of the weight folder can be used with `EpICLRegressor(weights="path/to/folder")`.

## Development

The scripts read the research checkpoints and code from `EPICL_RESEARCH`, the research repository:

```bash
EPICL_RESEARCH=/path/to/research_repo python scripts/export_weights.py --out release_weights      # build the weight folder
EPICL_RESEARCH=/path/to/research_repo PYTHONPATH=src python scripts/check_against_research.py --weights release_weights
EPICL_WEIGHTS=release_weights pytest tests/
```

## Citation

```bibtex
@article{braun2026epicl,
  title   = {{EpICL}: Epistemic Tabular Foundation Models for Full {Bayesian} Inference},
  author  = {Braun, Sacha and Jordan, Michael I. and Bach, Francis and Holzm{\"u}ller, David},
  journal = {arXiv preprint arXiv:2612.04473},
  year    = {2026}
}
```
