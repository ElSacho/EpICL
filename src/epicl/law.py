"""The predictive law of EpICL at the queries, from model.EpICLNet.law: K weighted draws (K = 1 for a plain head, 32 for
a latent one), each a Student-t process in its own warped space z, y = w^-1(z) target by target. Everything is in the
context-standardised y and follows the research code: the marginals as TabICL_DeepGP.compute_quantiles (K = 1) and
warp_hyper_infer.mixture_grid (K > 1), the split as bayes_risk.split_moments (over the K draws too)."""
from __future__ import annotations

import numpy as np
import torch
from scipy.special import stdtr, stdtrit
from scipy.stats import chi2, t as student
from torch import Tensor

from .gp import chol, chol_psd, unwarp, warp

N_GH, N_R, N_GRID, TAIL = 32, 32, 2048, 1e-7
W_MIN = 1e-12                                  # draws lighter than this are left out of the sums


def _gh(n: int, like: Tensor) -> tuple[Tensor, Tensor]:
    """Probabilists' Gauss-Hermite nodes and weights summing to 1."""
    z, w = (torch.as_tensor(v, dtype=like.dtype) for v in np.polynomial.hermite_e.hermegauss(n))
    return z, w / w.sum()


def quantiles(d: dict, alphas: np.ndarray, bins: int) -> Tensor:
    """The marginal quantiles (T, A) at the levels alphas."""
    a = np.asarray(alphas, dtype=np.float64)
    tot = d["var_f"] + d["noise"]
    if len(d["w"]) == 1:                       # a warped Student-t: its t quantiles in z, warped back
        nu = float(d["nu"][0])
        q = torch.as_tensor(student.ppf(np.clip(a, 1e-6, 1 - 1e-6), df=nu), dtype=tot.dtype)
        q = d["mu"][0, :, None] + (tot[0].sqrt() * np.sqrt((nu - 2) / nu))[:, None] * q
        return unwarp(q, d["wp"][0], bins)
    ge, F = mixture_grid(d, tot, bins)
    return torch.stack([torch.as_tensor(np.interp(a, F[i].numpy(), ge[i].numpy())) for i in range(len(ge))])


def mixture_grid(d: dict, tot: Tensor, bins: int) -> tuple[Tensor, Tensor]:
    """Per target, y-values (T, N + 1) at the edges of a z-grid and the mixture CDF there, exact at the grid points
    because each warp is monotone: the grid is uniform in the z of the heaviest draw, mapped to y by its w^-1, over
    every weighted draw's tail..1 - tail range, and each draw's CDF is read through its own w_k (mixture_grid)."""
    w, mu, wp = d["w"], d["mu"], d["wp"]
    nu = d["nu"].reshape(-1, 1)
    sc = (tot * (nu - 2) / nu).sqrt()
    q = torch.as_tensor(stdtrit(nu.numpy(), TAIL), dtype=mu.dtype)
    on = w > 1e-9 * w.max()
    r = int(w.argmax())
    k = int(on.sum())
    lo = warp(unwarp(mu[on, :, None] + (q[on] * sc[on])[..., None], wp[on], bins), wp[r].expand(k, -1, -1), bins)[0].amin(0)
    hi = warp(unwarp(mu[on, :, None] - (q[on] * sc[on])[..., None], wp[on], bins), wp[r].expand(k, -1, -1), bins)[0].amax(0)
    zr = lo + (hi - lo) * torch.linspace(0, 1, N_GRID + 1, dtype=mu.dtype)
    e = unwarp(zr, wp[r], bins)                                                     # (T, N + 1) in y
    F = sum(float(w[j]) * torch.as_tensor(stdtr(float(nu[j]), ((warp(e, wp[j], bins)[0] - mu[j, :, None]) / sc[j, :, None]).numpy()))
            for j in range(len(w)))
    F[:, 0], F[:, -1] = 0.0, 1.0
    return e, F


def split(d: dict, bins: int, device: str = "cpu") -> dict:
    """The predictive mean and the law of total variance of y, per target, by quadrature on the marginals: given a draw
    k, y = w_k^-1(mu_k + sqrt(r) (sigma_f z1 + sigma z2)), z1, z2 ~ N(0, 1) by Gauss-Hermite, r = (nu_k - 2) / chi2_nu_k
    at N_R quantile midpoints (rescaled to E r = 1). epi2 = Var_{k, z1, r} E_z2[y] (the function, its Student-t scale
    and the latent draw are epistemic), alea2 = E_{k, z1, r} Var_z2[y] (bayes_risk.split_moments for K = 1). device: where
    the quadrature runs."""
    z, zw = (v.to(device) for v in _gh(N_GH, d["mu"]))
    d = {k: d[k].to(device) for k in ("w", "nu", "mu", "var_f", "noise", "wp")}
    mean = m2 = alea2 = 0
    for k in torch.nonzero(d["w"] >= W_MIN * d["w"].max()).flatten().tolist():
        mu, epi, sig = d["mu"][k, :, None, None], d["var_f"][k, :, None, None].sqrt(), d["noise"][k, :, None, None].sqrt()
        nu = float(d["nu"][k])
        r = (nu - 2) / chi2.ppf((np.arange(N_R) + 0.5) / N_R, nu)
        m1 = s2 = va = 0
        for rr in r / r.mean():
            y = mu + rr ** 0.5 * (epi * z[:, None] + sig * z[None, :])          # (T, z1, z2)
            y = unwarp(y.flatten(1), d["wp"][k], bins).view(y.shape)
            e = (y * zw).sum(-1)                                                # E_z2[y | z1, r]
            m1, s2 = m1 + (e * zw).sum(-1) / len(r), s2 + (e ** 2 * zw).sum(-1) / len(r)
            va = va + ((y ** 2 * zw).sum(-1) - e ** 2).clamp_min(0).mul(zw).sum(-1) / len(r)
        w = float(d["w"][k])
        mean, m2, alea2 = mean + w * m1, m2 + w * s2, alea2 + w * va
    return {"mean": mean.cpu(), "epi2": (m2 - mean ** 2).clamp_min(0).cpu(), "alea2": alea2.cpu()}


def _interp(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    """np.interp row by row: x (T, M) on the increasing rows xp (T, N) of fp (T, N), clamped to the ends."""
    i = torch.searchsorted(xp.contiguous(), x.contiguous()).clamp(1, xp.shape[1] - 1)
    x0, x1, f0, f1 = xp.gather(1, i - 1), xp.gather(1, i), fp.gather(1, i - 1), fp.gather(1, i)
    return f0 + ((x - x0) / (x1 - x0).clamp_min(1e-300)).clamp(0, 1) * (f1 - f0)


def sample(d: dict, n: int, noise: bool, bins: int, gen: torch.Generator, icdf=None) -> Tensor:
    """Joint draws (n, T). A draw k by its weight, a Student-t scale r = (nu_k - 2) / chi2_nu_k per joint draw and the
    function jointly over the targets, f = L_k a with L_k L_k^T the draw's function covariance. noise: the labels,
    y = w_k^-1(mu_k + sqrt(r) (f + sigma_k e)) with one e per target. Not noise: the mean function of that draw,
    E_e[y | k, r, f], the noise averaged out through the warp by Gauss-Hermite (the paper's function draws; their
    variance is epi2). icdf(k, y): a further monotone map of draw k's values (the copula's), applied before the
    average."""
    ks = torch.multinomial(d["w"] / d["w"].sum(), n, replacement=True, generator=gen)
    T = d["mu"].shape[1]
    e, we = _gh(N_GH, d["mu"])
    out = torch.empty(n, T, dtype=torch.float64)
    for k in ks.unique().tolist():
        sel = ks == k
        m, nu, sig = int(sel.sum()), float(d["nu"][k]), d["noise"][k].sqrt()
        f = torch.randn(m, T, generator=gen, dtype=torch.float64) @ chol_psd(d["cov"][k]).T
        eps = torch.randn(m, T, generator=gen, dtype=torch.float64) if noise else None
        r = torch.as_tensor((nu - 2) / chi2.ppf(torch.rand(m, generator=gen, dtype=torch.float64).numpy(), nu)).sqrt()[:, None]
        back = lambda z: unwarp(z.T, d["wp"][k], bins) if icdf is None else icdf(k, unwarp(z.T, d["wp"][k], bins))   # (T, m)
        if noise:
            out[sel] = back(d["mu"][k] + r * (f + sig * eps)).T
        else:
            out[sel] = sum(float(wg) * back(d["mu"][k] + r * (f + sig * float(eg))) for eg, wg in zip(e, we)).T
    return out


def mean_quantiles(d: dict, alphas: np.ndarray, bins: int, icdf=None, n_r: int = 8) -> Tensor:
    """Quantiles (T, A) of the posterior of the conditional mean E[y | x], exactly (the paper's credible intervals,
    coverage.py): given a draw k and a Student-t scale r, the mean theta = E_e[w_k^-1(mu_k + sqrt(r) (sigma_f a +
    sigma e))] is a non-decreasing function of the function's score a ~ N(0, 1), tabulated on a grid of a (the noise e
    by Gauss-Hermite). So P(theta <= v) = sum_c W_c Phi(a_c(v)) over the components c = (k, r), a_c(v) where component
    c reaches v, and the quantiles follow by bisection. Draws lighter than 1e-6 x the heaviest are left out. icdf(k, y):
    as in sample."""
    e, we = _gh(N_GH, d["mu"])
    A = torch.linspace(-4, 4, 81, dtype=d["mu"].dtype)
    tabs, W = [], []
    for k in torch.nonzero(d["w"] > 1e-6 * d["w"].max()).flatten().tolist():
        mu, sf, sn = d["mu"][k][:, None, None], d["var_f"][k].sqrt()[:, None, None], d["noise"][k].sqrt()[:, None, None]
        nu = float(d["nu"][k])
        r = (nu - 2) / chi2.ppf((np.arange(n_r) + 0.5) / n_r, nu)
        for rr in r / r.mean():
            y = unwarp((mu + rr ** 0.5 * (sf * A[:, None] + sn * e[None, :])).flatten(1), d["wp"][k], bins)   # (T, 81 G)
            y = y if icdf is None else icdf(k, y)
            tabs.append(torch.cummax((y.view(len(mu), len(A), -1) * we).sum(-1), -1).values)                 # theta_c(a)
            W.append(float(d["w"][k]) / n_r)
    W = torch.tensor(W, dtype=A.dtype) / sum(W)
    grid = A.expand(len(tabs[0]), -1)

    def cdf(v: Tensor) -> Tensor:                           # P(theta <= v), v (T, 1)
        return sum(W[c] * torch.special.ndtr(_interp(v, tab, grid)) for c, tab in enumerate(tabs))
    lo0 = torch.stack([t[:, 0] for t in tabs]).amin(0)[:, None]
    hi0 = torch.stack([t[:, -1] for t in tabs]).amax(0)[:, None]
    out = []
    for a in np.asarray(alphas, dtype=np.float64):
        lo, hi = lo0.clone(), hi0.clone()
        for _ in range(50):
            mid = (lo + hi) / 2
            below = cdf(mid) < a
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        out.append(((lo + hi) / 2)[:, 0])
    return torch.stack(out, 1)


def _t_logpdf(r2: Tensor, logdet: Tensor, nu: float, dim: int) -> Tensor:
    """log density of a dim-variate Student-t with nu degrees of freedom parametrised by its COVARIANCE (nu > 2), as
    tabicl_deepgp.tp_nll: r2 the squared Mahalanobis distance under the covariance, logdet its log-determinant."""
    return (torch.lgamma(torch.tensor((nu + dim) / 2, dtype=r2.dtype)) - torch.lgamma(torch.tensor(nu / 2, dtype=r2.dtype))
            - 0.5 * dim * np.log((nu - 2) * np.pi) - 0.5 * logdet - 0.5 * (nu + dim) * torch.log1p(r2 / (nu - 2)))


def marginal_logpdf(d: dict, y: Tensor, bins: int) -> Tensor:
    """log p(y_t) of each target (T,): the mixture over the draws of warped Student-t densities, the Jacobian of each
    draw's warp included."""
    lp = []
    for k in range(len(d["w"])):
        z, jac = warp(y[:, None], d["wp"][k], bins)
        tot = d["var_f"][k] + d["noise"][k]
        lp.append(torch.log(d["w"][k]) + _t_logpdf((z[:, 0] - d["mu"][k]) ** 2 / tot, tot.log(), float(d["nu"][k]), 1)
                  + jac[:, 0])
    return torch.logsumexp(torch.stack(lp), 0)


def marginal_cdf(d: dict, y: Tensor, bins: int) -> Tensor:
    """P(Y_t <= y_t) of each target (T,), under the mixture."""
    out = 0
    for k in range(len(d["w"])):
        nu = float(d["nu"][k])
        sc = ((d["var_f"][k] + d["noise"][k]) * (nu - 2) / nu).sqrt()
        z = warp(y[:, None], d["wp"][k], bins)[0][:, 0]
        out = out + float(d["w"][k]) * torch.as_tensor(stdtr(nu, ((z - d["mu"][k]) / sc).numpy()))
    return out


def joint_logpdf(d: dict, y: Tensor, bins: int) -> Tensor:
    """log p(y_1, ..., y_T) of the block under the joint law (a scalar): each draw a multivariate Student-t in its own
    warped space (covariance K_f + the noise, nu + n degrees of freedom, tabicl_deepgp.tp_nll) with the Jacobian of its
    warp, mixed over the draws. Needs the function covariance (joint law)."""
    lp = []
    for k in range(len(d["w"])):
        z, jac = warp(y[:, None], d["wp"][k], bins)
        r = (z[:, 0] - d["mu"][k])[:, None]
        L = chol(d["cov"][k] + torch.diag(d["noise"][k]))
        q = (r * torch.cholesky_solve(r, L)).sum()
        logdet = 2 * L.diagonal().log().sum()
        lp.append(torch.log(d["w"][k]) + _t_logpdf(q, logdet, float(d["nu"][k]), len(y)) + jac.sum())
    return torch.logsumexp(torch.stack(lp), 0)


def function_cov(d: dict, bins: int, icdf=None) -> Tensor:
    """The covariance of the function between the targets, moment-matched in y (T, T): per draw k, K_f in its warped
    space scaled at each target by J_k = sd_y / sd_z of the function warped back (Gauss-Hermite in one dimension), plus
    the spread of the draws' function means: sum_k w_k (J_k K_k J_k + (m_k - m)(m_k - m)^T). icdf(k, y): a further
    monotone map of draw k's values (the copula's), applied before the moments."""
    xg, wg = _gh(N_GH, d["mu"])
    w = d["w"] / d["w"].sum()
    m, J = [], []
    for k in range(len(w)):
        sd = d["var_f"][k].clamp_min(0).sqrt()
        v = unwarp(d["mu"][k][:, None] + sd[:, None] * xg, d["wp"][k], bins)          # (T, N_GH)
        if icdf is not None:
            v = icdf(k, v)
        mk = (v * wg).sum(-1)
        m.append(mk)
        J.append((((v - mk[:, None]) ** 2 * wg).sum(-1) / d["var_f"][k].clamp_min(1e-300)).sqrt())
    mean = sum(float(w[k]) * m[k] for k in range(len(w)))
    cov = sum(float(w[k]) * (J[k][:, None] * d["cov"][k] * J[k][None, :] + torch.outer(m[k] - mean, m[k] - mean))
              for k in range(len(w)))
    return 0.5 * (cov + cov.T)
