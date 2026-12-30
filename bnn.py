"""Bayesian neural network (BNN) with Pyro, trained with stochastic variational inference (SVI), for robust regression.

Model: y = f_w(x) + ε, with f_w a tanh MLP, weights ~ N(0, 1/√fan_in), biases ~ N(0, 1), σ ~ HalfNormal(1).
Likelihoods:
    "gaussian"          ε ~ N(0, σ²)
    "laplace"           ε ~ Laplace(0, σ)
    "studentt"          ε ~ σ · T(ν), ν > 1 learned as a parameter (point estimate)
    "gaussian_uniform"  Gaussian-uniform mixture with a binary inlier/outlier variable (in the spirit of chained
                        GPs). The network has TWO outputs:
                            output 1 (linear):  f(x), mean of the Gaussian component
                            output 2 (sigmoid): π(x) = P(inlier | x)
                            p(y | x) = π(x) · N(y; f(x), σ²) + (1 − π(x)) · U(y; y_min, y_max)   (binary integrated out)
                        σ = σ₀ + σ_min (σ_min prevents the collapse σ → 0). Support of the uniform: training range
                        of y widened by `uniform_margin` on each side.

Inference: AutoLowRankMultivariateNormal guide (joint Gaussian with low-rank correlations), small initial scale,
means initialised with a prior sample, ClippedAdam with decaying lr (from lr to lr/10), full batch.
TEMPERED posterior: the KL is weighted by β < 1 (annealed from 0.01 to β during the first half of training).

Scales: X is standardised inside the estimator; y must ALREADY be standardised. Outputs are on that scale.
"""
import time

import numpy as np
import pyro
import pyro.distributions as dist
import torch
from pyro import poutine
from pyro.infer import SVI, Predictive, Trace_ELBO
from pyro.infer.autoguide import AutoLowRankMultivariateNormal
from pyro.infer.autoguide.initialization import init_to_sample
from pyro.nn import PyroModule, PyroSample

LIKELIHOODS = ("gaussian", "laplace", "studentt", "gaussian_uniform")


class _BayesianMLP(PyroModule):
    def __init__(self, d_in, layers, beta, likelihood="gaussian", support=None, sigma_min=0.0):
        super().__init__()
        self.beta = beta   # mutable dict {"value": ...}: weight of the KL of the latents (weights and σ) in the ELBO
        self.likelihood = likelihood
        self.support, self.sigma_min = support, sigma_min
        self.gu = likelihood == "gaussian_uniform"
        dims = [d_in, *layers, 2 if self.gu else 1]
        self.linears = PyroModule[torch.nn.ModuleList](
            [PyroModule[torch.nn.Linear](a, b) for a, b in zip(dims[:-1], dims[1:])])
        for layer, (a, b) in zip(self.linears, zip(dims[:-1], dims[1:])):
            layer.weight = PyroSample(dist.Normal(0., 1. / a**0.5).expand([b, a]).to_event(2))
            layer.bias = PyroSample(dist.Normal(0., 1.).expand([b]).to_event(1))

    def forward(self, x, y=None):
        # The latents (weights and σ) are scaled by β: the KL weighs β and the likelihood weighs 1
        with poutine.scale(scale=self.beta["value"]):
            h = x
            for i, layer in enumerate(self.linears):
                h = layer(h)
                if i < len(self.linears) - 1:
                    h = torch.tanh(h)
            f = h[..., 0]                                       # output 1: mean (linear)
            sigma = pyro.sample("sigma", dist.HalfNormal(1.0))
            if self.gu:
                sigma = sigma + self.sigma_min
                o2 = h[..., 1]                                  # output 2, before the sigmoid
        pyro.deterministic("f", f)
        pyro.deterministic("s", sigma * torch.ones_like(f))
        if self.gu:
            pyro.deterministic("p_inlier", torch.sigmoid(o2))   # π(x) = P(inlier | x)
            if y is not None:
                y_min, y_max = self.support
                with pyro.plate("data", x.shape[0]):
                    # log π = logsigmoid(o₂), log(1 − π) = logsigmoid(−o₂): stable even when π → 0 or 1
                    log_inlier = torch.nn.functional.logsigmoid(o2) + dist.Normal(f, sigma).log_prob(y)
                    log_outlier = torch.nn.functional.logsigmoid(-o2) - torch.log(torch.tensor(y_max - y_min))
                    pyro.factor("obs", torch.logaddexp(log_inlier, log_outlier))   # binary integrated out
            return f
        with pyro.plate("data", x.shape[0]):
            if self.likelihood == "laplace":
                noise = dist.Laplace(f, sigma)
            elif self.likelihood == "studentt":
                nu = pyro.param("nu", torch.tensor(4.0), constraint=dist.constraints.greater_than(1.0))
                noise = dist.StudentT(nu, f, sigma)
            else:
                noise = dist.Normal(f, sigma)
            pyro.sample("obs", noise, obs=y)
        return f


class BNNRegressor:
    """sklearn-style estimator: fit(X, y) and latent(X) (mean and variance of f over the weight samples).

    Parameters:
        likelihood      one of LIKELIHOODS
        layers          hidden layer sizes
        beta            KL weight (tempered posterior)
        lr, steps       ClippedAdam: initial rate (decays to lr/10) and number of steps (full batch)
        rank            rank of the guide covariance
        init_scale      initial scale of the guide
        n_samples       posterior samples for prediction
        seed            Pyro/PyTorch seed
        sigma_min, uniform_margin   "gaussian_uniform" only
    """

    def __init__(self, likelihood="gaussian", layers=(64, 32), beta=0.01, lr=0.01, steps=5000, rank=10,
                 init_scale=0.01, n_samples=500, seed=42, sigma_min=0.05, uniform_margin=0.5):
        if likelihood not in LIKELIHOODS:
            raise ValueError(f"likelihood must be one of {LIKELIHOODS}")
        self.likelihood = likelihood
        self.layers, self.final_beta, self.lr, self.steps = tuple(layers), beta, lr, steps
        self.rank, self.init_scale, self.n_samples, self.seed = rank, init_scale, n_samples, seed
        self.sigma_min, self.uniform_margin = sigma_min, uniform_margin

    def _x(self, X):
        return torch.as_tensor((np.asarray(X, dtype=float).reshape(len(X), -1) - self.mu_x) / self.sd_x,
                               dtype=torch.float32)

    def fit(self, X, y):
        Xn = np.asarray(X, dtype=float).reshape(len(X), -1)
        self.mu_x, self.sd_x = Xn.mean(0), np.where(Xn.std(0) == 0, 1.0, Xn.std(0))
        Xt, yt = self._x(Xn), torch.as_tensor(np.asarray(y, dtype=float), dtype=torch.float32)
        pyro.clear_param_store(); pyro.set_rng_seed(self.seed); torch.manual_seed(self.seed)
        self.beta = {"value": 1.0}
        self.support = None
        if self.likelihood == "gaussian_uniform":
            lo, hi = float(yt.min()), float(yt.max())
            self.support = (lo - self.uniform_margin * (hi - lo), hi + self.uniform_margin * (hi - lo))
            self._X_train, self._y_train = Xn, np.asarray(y, dtype=float)
        self.model = _BayesianMLP(Xt.shape[1], self.layers, self.beta, self.likelihood,
                                  support=self.support, sigma_min=self.sigma_min)
        self.guide = AutoLowRankMultivariateNormal(self.model, rank=self.rank, init_scale=self.init_scale,
                                                   init_loc_fn=init_to_sample)
        scaled_guide = lambda *a, **k: poutine.scale(self.guide, scale=self.beta["value"])(*a, **k)
        lrd = 0.1 ** (1 / self.steps)   # the lr decays from lr to lr/10 over training
        svi = SVI(self.model, scaled_guide, pyro.optim.ClippedAdam({"lr": self.lr, "lrd": lrd}), loss=Trace_ELBO())
        self.history, t0 = [], time.time()   # loss (−ELBO) every 500 steps
        for step in range(1, self.steps + 1):
            # annealing: the KL weight rises from 0.01 to β in the first half and then stays at β
            self.beta["value"] = min(self.final_beta, 0.01 + step / (0.5 * self.steps))
            loss = svi.step(Xt, yt)
            if step % 500 == 0:
                self.history.append({"step": step, "seconds": time.time() - t0, "loss": loss})
        self.beta["value"] = 1.0
        self.nu = float(pyro.param("nu").item()) if self.likelihood == "studentt" else None
        return self

    def _samples(self, X):
        """Samples (S, n) of f, σ and, for "gaussian_uniform", of π(x) = P(inlier | x)."""
        sites = ["f", "s"] + (["p_inlier"] if self.likelihood == "gaussian_uniform" else [])
        pyro.set_rng_seed(self.seed)   # same samples on every call: reproducible results
        with torch.no_grad():
            p = Predictive(self.model, guide=self.guide, num_samples=self.n_samples, return_sites=sites)(self._x(X))
        p_in = p["p_inlier"].reshape(self.n_samples, -1).numpy() if "p_inlier" in p else None
        return p["f"].reshape(self.n_samples, -1).numpy(), p["s"].reshape(self.n_samples, -1).numpy(), p_in

    def latent(self, X):
        """Mean and variance of f over the weight samples (standardised y scale).
        For "gaussian_uniform", f is the mean of the Gaussian (inlier) component."""
        f = self._samples(X)[0]
        return f.mean(0), f.var(0)

    def logpdf(self, X, y):
        """log p(y | x) under the predictive of y (noise included), point by point, standardised y scale:
        the average over the weight samples of p(y | f_s, σ_s), i.e. log (1/S) Σ_s p(y | f_s, σ_s).
        For "gaussian_uniform", p(y | ·) is only the Gaussian (inlier) component N(y; f_s, σ_s²):
        π_s and the uniform are left out, so the NLPD scores the same component as the point prediction."""
        from scipy.special import gammaln, logsumexp
        y = np.asarray(y, dtype=float)
        f, s, p_in = self._samples(X)
        r = y[None, :] - f
        if self.likelihood == "laplace":
            lp = -np.log(2 * s) - np.abs(r) / s
        elif self.likelihood == "studentt":
            nu = self.nu
            lp = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - np.log(s)
                  - (nu + 1) / 2 * np.log1p((r / s) ** 2 / nu))
        else:
            lp = -0.5 * np.log(2 * np.pi * s**2) - r**2 / (2 * s**2)   # Gaussian, or the inlier component of GU
        return logsumexp(lp, axis=0) - np.log(f.shape[0])

    def inlier_probability_train(self):
        """P(inlier | x, y) for each training point ("gaussian_uniform"), by Monte Carlo over the weights:
            P(b = 1 | x, y) = Σ_s π_s · N(y; f_s, σ_s²) / Σ_s [π_s · N(y; f_s, σ_s²) + (1 − π_s) · U(y)]
        """
        from scipy.special import logsumexp
        f, s, p_in = self._samples(self._X_train)
        pi = np.clip(p_in, 1e-12, 1 - 1e-12)
        log_n = np.log(pi) - 0.5 * np.log(2 * np.pi * s**2) - (self._y_train - f) ** 2 / (2 * s**2)
        log_u = np.log(1 - pi) - np.log(self.support[1] - self.support[0])
        return np.exp(logsumexp(log_n, axis=0) - logsumexp(np.logaddexp(log_n, log_u), axis=0))

    def final_loss(self):
        """−ELBO at the last recorded step: criterion to choose among restarts (lower is better)."""
        return self.history[-1]["loss"]
