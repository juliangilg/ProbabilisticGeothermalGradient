"""Sparse variational Gaussian processes (SVGP, Hensman et al. 2015) with GPyTorch, for robust regression.

Likelihoods:
    "gaussian"          y = f(x) + ε,  ε ~ N(0, σ²)
    "laplace"           ε ~ Laplace(0, b)
    "studentt"          ε ~ s · T(ν), with ν learned
    "gaussian_uniform"  Gaussian-uniform mixture with a binary inlier/outlier variable, as a chained GP
                        (Saul et al., 2016), with TWO independent latent GPs:
                            f(x) ~ GP → mean of the Gaussian component
                            g(x) ~ GP → π(x) = sigmoid(g(x)) = P(inlier | x)
                            p(y | f, g) = π · N(y; f, σ²) + (1 − π) · U(y; y_min, y_max)   (binary variable integrated out)
                        σ = softplus(θ) + σ_min (global). The support of the uniform is the training range of y
                        widened by `uniform_margin` on each side. The expected term of the ELBO has no closed form:
                        it is computed with 2D Gauss-Hermite quadrature (n_gh × n_gh nodes per point).

Prior: f ~ GP(c, k), constant mean c and k = ScaleKernel(RBF-ARD). Inducing points: the first M of a permutation
of the training inputs (M = None → all of them, i.e. a full variational GP), FIXED.
Training: full-batch Adam for `max_iter` iterations, maximising the ELBO.

Scales: X is standardised inside the estimator. y must ALREADY be standardised (mean 0, standard deviation 1);
all outputs (mean, variance, σ) are on that scale.
"""
import time

import gpytorch
import numpy as np
import torch

LIKELIHOODS = ("gaussian", "laplace", "studentt", "gaussian_uniform")


class _SVGP(gpytorch.models.ApproximateGP):
    """Single-output SVGP, or n_latents independent latent GPs (each with its own q(u), mean and kernel)."""

    def __init__(self, Z, n_latents=None, initial_lengthscale=None):
        batch = torch.Size([]) if n_latents is None else torch.Size([n_latents])
        if n_latents is not None:
            Z = Z.unsqueeze(0).repeat(n_latents, 1, 1)   # same inducing points for every latent GP
        q_u = gpytorch.variational.CholeskyVariationalDistribution(Z.shape[-2], batch_shape=batch)
        strategy = gpytorch.variational.VariationalStrategy(self, Z, q_u, learn_inducing_locations=False)
        if n_latents is not None:
            strategy = gpytorch.variational.IndependentMultitaskVariationalStrategy(strategy, num_tasks=n_latents)
        super().__init__(strategy)
        self.mean = gpytorch.means.ConstantMean(batch_shape=batch)
        self.k = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=Z.shape[-1], batch_shape=batch), batch_shape=batch)
        if initial_lengthscale is not None:   # starting value (standardised X); learned afterwards
            self.k.base_kernel.lengthscale = float(initial_lengthscale)

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean(x), self.k(x))


class GaussianUniformLikelihood(gpytorch.likelihoods.Likelihood):
    """p(y | f, g) = sigmoid(g) · N(y; f, σ²) + sigmoid(−g) · U(y; y_min, y_max), for two latent GPs (f, g).

    expected_log_prob: E_q[log p(y | f, g)] per point, with f and g independent Gaussians a posteriori at each
    point, by 2D Gauss-Hermite quadrature. Only used in the ELBO (not for prediction).
    """

    def __init__(self, support, sigma_min=0.05, initial_sigma=0.5, n_gh=20):
        super().__init__()
        self.y_min, self.y_max = float(support[0]), float(support[1])
        self.sigma_min = float(sigma_min)
        # σ = softplus(θ) + σ_min; θ is initialised so that σ starts at initial_sigma
        self.raw_sigma = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(initial_sigma - sigma_min)))))
        x, w = np.polynomial.hermite.hermgauss(n_gh)
        self.register_buffer("gh_x", torch.as_tensor(x))
        self.register_buffer("gh_w", torch.as_tensor(w / np.sqrt(np.pi)))   # normalised weights (sum to 1)

    @property
    def sigma(self):
        return torch.nn.functional.softplus(self.raw_sigma) + self.sigma_min

    def log_mixture(self, y, f, g):
        """log p(y | f, g), stable even when π → 0 or 1 (logsigmoid + logaddexp)."""
        log_inlier = torch.nn.functional.logsigmoid(g) + torch.distributions.Normal(f, self.sigma).log_prob(y)
        log_outlier = torch.nn.functional.logsigmoid(-g) - np.log(self.y_max - self.y_min)
        return torch.logaddexp(log_inlier, log_outlier)

    def expected_log_prob(self, observations, function_dist, *args, **kwargs):
        m, v = function_dist.mean, function_dist.variance   # (n, 2): column 0 = f, column 1 = g
        x, w = self.gh_x.to(m.dtype), self.gh_w.to(m.dtype)
        r2 = np.sqrt(2.0)
        # K × K grid nodes: f = m_f + √2·s_f·x_i, g = m_g + √2·s_g·x_j
        f = m[..., 0, None, None] + r2 * torch.sqrt(torch.clamp(v[..., 0], min=1e-12))[..., None, None] * x[:, None]
        g = m[..., 1, None, None] + r2 * torch.sqrt(torch.clamp(v[..., 1], min=1e-12))[..., None, None] * x[None, :]
        lp = self.log_mixture(observations[..., None, None], f, g)   # (n, K, K)
        return (lp * (w[:, None] * w[None, :])).sum((-2, -1))

    def forward(self, function_samples, *args, **kwargs):
        raise NotImplementedError("The Gaussian-uniform mixture is only used in the ELBO")


class SVGPRegressor:
    """sklearn-style estimator: fit(X, y) and latent(X) (posterior mean and variance of f).

    Parameters:
        likelihood            one of LIKELIHOODS
        lr, max_iter          Adam: learning rate and iterations (full batch)
        initial_lengthscale   starting lengthscale (standardised X); None = GPyTorch default (0.693)
        seed                  seed for PyTorch, the order of the inducing points and the Monte Carlo samples of inlier_probability_train
        sigma_min, uniform_margin, n_gh, n_samples   "gaussian_uniform" only (σ starts at 0.5)
    """

    def __init__(self, likelihood="gaussian", lr=0.05, max_iter=500, initial_lengthscale=None,
                 seed=42, sigma_min=0.05, uniform_margin=0.5, n_gh=20, n_samples=1000):
        if likelihood not in LIKELIHOODS:
            raise ValueError(f"likelihood must be one of {LIKELIHOODS}")
        self.likelihood_type = likelihood
        self.lr, self.max_iter, self.seed = lr, max_iter, seed
        self.initial_lengthscale = initial_lengthscale
        self.sigma_min = sigma_min
        self.uniform_margin, self.n_gh, self.n_samples = uniform_margin, n_gh, n_samples
        self.dtype = torch.float64

    def _x(self, X):
        return torch.as_tensor((np.asarray(X, dtype=float).reshape(len(X), -1) - self.mu_x) / self.sd_x, dtype=self.dtype)

    @property
    def gu(self):
        return self.likelihood_type == "gaussian_uniform"

    def fit(self, X, y):
        Xn = np.asarray(X, dtype=float).reshape(len(X), -1)
        yn = np.asarray(y, dtype=float)
        self.mu_x, self.sd_x = Xn.mean(0), np.where(Xn.std(0) == 0, 1.0, Xn.std(0))
        Xt, yt = self._x(Xn), torch.as_tensor(yn, dtype=self.dtype)

        torch.manual_seed(self.seed)
        # Inducing points: all training points, in a seeded random order. The order does not change the model,
        # but it changes the floating-point rounding; it is kept so that the published results are reproduced exactly.
        Z = Xt[np.random.default_rng(self.seed).choice(len(Xt), size=len(Xt), replace=False)].clone()
        self.model = _SVGP(Z, n_latents=2 if self.gu else None,
                           initial_lengthscale=self.initial_lengthscale).to(dtype=self.dtype)
        if self.gu:
            lo, hi = float(yn.min()), float(yn.max())
            self.support = (lo - self.uniform_margin * (hi - lo), hi + self.uniform_margin * (hi - lo))
            self.likelihood = GaussianUniformLikelihood(self.support, self.sigma_min, n_gh=self.n_gh)
            self._X_train, self._y_train = Xn, yn
        else:
            self.likelihood = {"gaussian": gpytorch.likelihoods.GaussianLikelihood,
                               "laplace": gpytorch.likelihoods.LaplaceLikelihood,
                               "studentt": gpytorch.likelihoods.StudentTLikelihood}[self.likelihood_type]()
        self.likelihood = self.likelihood.to(dtype=self.dtype)
        self.model.train(); self.likelihood.train()
        opt = torch.optim.Adam(list(self.model.parameters()) + list(self.likelihood.parameters()), lr=self.lr)
        elbo = gpytorch.mlls.VariationalELBO(self.likelihood, self.model, num_data=len(yt))

        self.history, t0 = [], time.time()   # total ELBO every 100 iterations
        for it in range(1, self.max_iter + 1):
            opt.zero_grad()
            loss = -elbo(self.model(Xt), yt)   # −ELBO averaged per data point
            loss.backward()
            opt.step()
            if it % 100 == 0:
                self.history.append({"iteration": it, "seconds": time.time() - t0,
                                     "elbo": -float(loss.detach()) * len(yt)})
        self.model.eval(); self.likelihood.eval()
        return self

    def latent(self, X):
        """Posterior mean and variance of f (noise-free), on the standardised y scale.
        For "gaussian_uniform", f is the mean of the Gaussian (inlier) component."""
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            q = self.model(self._x(X))
        m, v = q.mean.numpy(), q.variance.numpy()
        return (m[:, 0], v[:, 0]) if self.gu else (m, v)

    def _noise_logpdf(self, r):
        """log p_ε(r) of the noise (standardised y scale): Gaussian, Laplace or Student-t."""
        from scipy.special import gammaln
        s = self.noise_scale()
        if self.likelihood_type == "laplace":
            return -np.log(2 * s) - np.abs(r) / s
        if self.likelihood_type == "studentt":
            nu = float(self.likelihood.deg_free.detach())
            return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - np.log(s)
                    - (nu + 1) / 2 * np.log1p((r / s) ** 2 / nu))
        return -0.5 * np.log(2 * np.pi * s**2) - r**2 / (2 * s**2)

    def logpdf(self, X, y):
        """log p(y | x) under the predictive of y (noise included), point by point, on the standardised y scale.
            Gaussian:          N(y; μ_f, s_f² + σ²)  (closed form)
            Laplace, Student-t: ∫ p_ε(y − f) N(f; μ_f, s_f²) df  (1D Gauss-Hermite quadrature, 60 nodes)
            Gaussian-uniform:  only the Gaussian (inlier) component, N(y; μ_f, s_f² + σ²): π and the uniform
                               are left out, so the NLPD scores the same component as the point prediction
        """
        from scipy.special import logsumexp
        y = np.asarray(y, dtype=float)
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            q = self.model(self._x(X))
        m, v = q.mean.numpy(), np.maximum(q.variance.numpy(), 1e-12)
        if self.gu:
            var = v[:, 0] + self.noise_scale() ** 2   # inlier component of y: latent f + noise
            return -0.5 * np.log(2 * np.pi * var) - (y - m[:, 0]) ** 2 / (2 * var)
        if self.likelihood_type == "gaussian":
            var = v + self.noise_scale() ** 2
            return -0.5 * np.log(2 * np.pi * var) - (y - m) ** 2 / (2 * var)
        x, w = np.polynomial.hermite.hermgauss(60)
        f = m[:, None] + np.sqrt(2 * v)[:, None] * x[None, :]
        return logsumexp(self._noise_logpdf(y[:, None] - f) + np.log(w / np.sqrt(np.pi))[None, :], axis=1)

    def inlier_probability_train(self):
        """P(inlier | x, y) for each training point ("gaussian_uniform"), by Monte Carlo over the posterior of (f, g):
            P(b = 1 | x, y) = Σ_s π_s · N(y; f_s, σ²) / Σ_s [π_s · N(y; f_s, σ²) + (1 − π_s) · U(y)]
        """
        from scipy.special import logsumexp
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            q = self.model(self._x(self._X_train))
        m, v = q.mean.numpy(), q.variance.numpy()
        rng = np.random.default_rng(self.seed)
        e = rng.standard_normal((2, self.n_samples, len(m)))
        f = m[:, 0] + np.sqrt(np.maximum(v[:, 0], 1e-12)) * e[0]
        g = m[:, 1] + np.sqrt(np.maximum(v[:, 1], 1e-12)) * e[1]
        pi = np.clip(1 / (1 + np.exp(-g)), 1e-12, 1 - 1e-12)
        s = self.noise_scale()
        log_n = np.log(pi) - 0.5 * np.log(2 * np.pi * s**2) - (self._y_train - f) ** 2 / (2 * s**2)
        log_u = np.log(1 - pi) - np.log(self.support[1] - self.support[0])
        return np.exp(logsumexp(log_n, axis=0) - logsumexp(np.logaddexp(log_n, log_u), axis=0))

    def noise_scale(self):
        """Noise scale on the standardised y scale (σ of the Gaussian, b of the Laplace or s of the Student-t)."""
        if self.gu:
            return float(self.likelihood.sigma.detach())
        return float(np.sqrt(self.likelihood.noise.detach().item()))

    def hyperparameters(self):
        """Learned hyperparameters (standardised X and y). For "gaussian_uniform", lists [f, g]."""
        k = self.model.k
        a = lambda t: t.detach().numpy().ravel().tolist()
        h = {"lengthscale": a(k.base_kernel.lengthscale), "outputscale": a(k.outputscale),
             "constant_mean": a(self.model.mean.constant), "noise_scale": self.noise_scale(),
             "final_elbo": self.history[-1]["elbo"]}
        if self.likelihood_type == "studentt":
            h["nu"] = float(self.likelihood.deg_free.detach())
        return h
