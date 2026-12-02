"""KumoEpi: Kumo-Tabular's marginals with EpICL's dependence and split (the paper's copula construction). The marginal
law of each target is Kumo's (QuantileLaw, from its 999 quantiles). The ranks follow EpICL's law: one view, one plain
head = its t copula (t_split, exactly the research copula_split); several views or latent draws = the copula of each
view's law (its draws mixed), the views' copulas mixed with equal weights (nature/new_bayes_risk/coverage.py
members_copula / copula_map): a label y_hat of view i maps to F^-1(G_i(y_hat)), G_i the view's marginal CDF."""
from __future__ import annotations

import numpy as np
import torch
from scipy.special import ndtr, stdtr
from scipy.stats import chi2, t as student
from torch import Tensor

from . import law as epi
from .gp import unwarp
from .law import _interp

TOL, MIN_BETA, MAX_BETA, N_TAIL = 1e-6, 0.01, 100.0, 20
MIN_SLOPE, MAX_SLOPE = 1e-6, 1e6


def _slope(q: Tensor, s: Tensor) -> Tensor:
    """The least-squares slope of q (T, k) against s (k,)."""
    s = s - s.mean()
    return ((q - q.mean(-1, keepdim=True)) * s).mean(-1) / (s ** 2).mean().clamp(min=TOL)


class QuantileLaw:
    """The law of the quantiles q (T, L) at levels 1 / (L + 1), ..., L / (L + 1): linear between them, exponential
    tails fitted on the 20 outermost quantiles of each side. This is TabICLv2's QuantileDistribution with
    tail_type="exp" and its exact moments."""

    def __init__(self, q: Tensor) -> None:
        self.q = q = q.double()
        self.lv = lv = torch.linspace(0, 1, q.shape[-1] + 2, dtype=q.dtype, device=q.device)[1:-1]
        k = min(N_TAIL, q.shape[-1] // 4)
        self.bl = _slope(q[..., :k], torch.log(lv[:k].clamp(min=TOL))).abs().clamp(MIN_BETA, MAX_BETA)
        self.br = _slope(q[..., -k:], torch.log((1 - lv[-k:]).clamp(min=TOL))).abs().clamp(MIN_BETA, MAX_BETA)
        self.al, self.ar = float(lv[0]), float(lv[-1])
        self.cl = q[..., 0] - self.bl * np.log(max(self.al, TOL))          # left tail: Q(a) = bl log a + cl
        self.cr = q[..., -1] + self.br * np.log(1 - min(self.ar, 1 - TOL))  # right tail: Q(a) = -br log(1 - a) + cr

    def icdf(self, p: Tensor) -> Tensor:
        """Quantiles at the levels p (T, m), row t of p for target t."""
        q, lv = self.q, self.lv
        i = (torch.searchsorted(lv, p.contiguous(), right=True) - 1).clamp(0, len(lv) - 2)
        t = ((p - lv[i]) / (lv[i + 1] - lv[i]).clamp(min=TOL)).clamp(0, 1)
        lo, hi = q.gather(-1, i), q.gather(-1, i + 1)
        mid = torch.where(p >= self.ar, q[:, -1:], lo + t * (hi - lo))
        left = self.bl[:, None] * torch.log(p.clamp(min=TOL)) + self.cl[:, None]
        right = -self.br[:, None] * torch.log((1 - p).clamp(min=TOL)) + self.cr[:, None]
        return torch.where(p < self.al, left, torch.where(p > self.ar, right, mid))

    def _cell(self, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """For y (T, m): the level F(y) and Q'(F(y)) inside the quantiles (linear), and which side's tail applies."""
        q, lv = self.q, self.lv
        i = (torch.searchsorted(q.contiguous(), y.contiguous(), right=True) - 1).clamp(0, q.shape[-1] - 2)
        q0, q1 = q.gather(-1, i), q.gather(-1, i + 1)
        dq = (q1 - q0).clamp(min=TOL * 1e-6)
        a = lv[i] + ((y - q0) / dq).clamp(0, 1) * (lv[i + 1] - lv[i])
        return a, dq / (lv[i + 1] - lv[i]), i

    def cdf(self, y: Tensor) -> Tensor:
        """F(y) at y (T, m), row t for target t: the inverse of icdf (TabICLv2's QuantileDistribution.cdf, exp tails)."""
        a = self._cell(y)[0]
        left = torch.exp(((y - self.cl[:, None]) / self.bl[:, None]).clamp(max=0)).clamp(max=self.al)
        right = (1 - torch.exp(-((y - self.cr[:, None]) / self.br[:, None]).clamp(min=0))).clamp(min=self.ar)
        return torch.where(y < self.q[:, :1], left, torch.where(y > self.q[:, -1:], right, a))

    def logpdf(self, y: Tensor) -> Tensor:
        """log f(y) = -log Q'(F(y)) at y (T, m), with TabICLv2's QuantileDistribution.log_prob conventions (exp tails):
        Q' = bl / a and br / (1 - a) in the tails, the levels floored at TOL, every slope clamped to [1e-6, 1e6]."""
        a, dqda, _ = self._cell(y)
        p = self.cdf(y)
        left, right = self.bl[:, None] / p.clamp(min=TOL), self.br[:, None] / (1 - p).clamp(min=TOL)
        dq = torch.where(y < self.q[:, :1], left, torch.where(y > self.q[:, -1:], right, dqda))
        return -torch.log(dq.clamp(MIN_SLOPE, MAX_SLOPE))

    def mean(self) -> Tensor:
        q, da = self.q, self.lv[1:] - self.lv[:-1]
        return self.al * (q[:, 0] - self.bl) + (da * (q[:, :-1] + q[:, 1:]) / 2).sum(-1) + (1 - self.ar) * (q[:, -1] + self.br)

    def var(self) -> Tensor:
        q, da = self.q, self.lv[1:] - self.lv[:-1]
        al, ar = self.bl, -self.br
        ez2 = (self.al * (q[:, 0] ** 2 - 2 * al * q[:, 0] + 2 * al ** 2)
               + (da * (q[:, :-1] ** 2 + q[:, :-1] * q[:, 1:] + q[:, 1:] ** 2) / 3).sum(-1)
               + (1 - self.ar) * (q[:, -1] ** 2 - 2 * ar * q[:, -1] + 2 * ar ** 2))
        return (ez2 - self.mean() ** 2).clamp_min(0)


def t_scales(dof: float, n_r: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The scale r' = dof / chi2_dof of the Student-t process, one per joint draw, at n_r Gauss-Hermite nodes in z
    (chi2 = chi2_dof^-1(Phi(z))), and their weights (sum 1)."""
    z, w = np.polynomial.hermite_e.hermegauss(n_r)
    return dof / chi2.ppf(ndtr(z), dof), w / w.sum()


def t_cdf(s: Tensor, dof: float) -> Tensor:
    """T_dof(s): the t copula's map from scores to levels."""
    return torch.as_tensor(stdtr(dof, s.cpu().numpy()), device=s.device)


def t_split(law: QuantileLaw, rho: Tensor, dof: float, n_gh: int = 20, n_r: int = 8) -> tuple[Tensor, Tensor]:
    """(epistemic, aleatoric) variance of each target under the t copula y = F^-1(T_dof(sqrt(r') (sqrt(rho) a +
    sqrt(1 - rho) e))): a the function's normal score and e the noise's, both N(0, 1), r' = dof / chi2_dof the scale of
    the Student-t process (one per joint draw), rho the function share of the head's variance. The epistemic state is
    (r', a): epi^2 = Var E_e[y] and alea^2 = E Var_e[y], by Gauss-Hermite in a and e and t_scales in r', both scaled to
    the exact Var y (tails included), so that they add up to it."""
    z, w = (torch.as_tensor(v, dtype=torch.float64, device=rho.device) for v in np.polynomial.hermite_e.hermegauss(n_gh))
    w, rho = w / w.sum(), rho.clamp(0, 1)
    u = (rho.sqrt()[:, None, None] * z[:, None] + (1 - rho).sqrt()[:, None, None] * z[None, :]).reshape(len(rho), -1)
    sr, wr = t_scales(dof, n_r)
    E, alea2 = [], 0
    for r, v in zip(sr, wr):
        y = law.icdf(t_cdf(float(np.sqrt(r)) * u, dof)).reshape(len(rho), n_gh, n_gh)
        E.append((y * w).sum(-1))                                                    # E_e[y | r', a]
        alea2 = alea2 + float(v) * ((((y - E[-1][..., None]) ** 2) * w).sum(-1) * w).sum(-1)
    E, wr = torch.stack(E), torch.as_tensor(wr, device=rho.device)
    epi2 = torch.einsum("r,rta,a->t", wr, (E - torch.einsum("r,rta,a->t", wr, E, w)[None, :, None]) ** 2, w)
    s = law.var() / (epi2 + alea2).clamp_min(1e-300)
    return epi2 * s, alea2 * s


def grids(views: list[dict], bins: int) -> list[tuple[Tensor, Tensor]]:
    """Each view's marginal CDF G_i tabulated per target: y-values (T, N + 1) and G_i there (law.mixture_grid on the
    view's draws, weights renormalised within the view)."""
    out = []
    for d in views:
        d = d | {"w": d["w"] / d["w"].sum()}
        out.append(epi.mixture_grid(d, d["var_f"] + d["noise"], bins))
    return out


def _levels(y: Tensor, grid: tuple[Tensor, Tensor]) -> Tensor:
    """G_i(y): the rank of y (T, M) under the view's marginal, kept off 0 and 1."""
    return _interp(y, *grid).clamp(1e-12, 1 - 1e-12)


def mix_split(views: list[dict], F: QuantileLaw, bins: int, n_gh: int = 20, n_r: int = 8) -> tuple[Tensor, Tensor]:
    """(epistemic, aleatoric) variance of each target under the mixed copulas: given view i and its draw k, y =
    F^-1(G_i(w_k^-1(mu_k + sqrt(r) (sigma_f a + sigma e)))), a and e normal scores by Gauss-Hermite, r = (nu_k - 2) /
    chi2_nu_k at n_r quantile midpoints (E r = 1). epi2 = Var_{i, k, r, a} E_e[y], alea2 = E Var_e[y], both scaled to
    the exact Var y of F (coverage.py predict_lat). Draws lighter than 1e-6 x the heaviest are left out, as there."""
    z, zw = (torch.as_tensor(v, dtype=torch.float64) for v in np.polynomial.hermite_e.hermegauss(n_gh))
    zw = zw / zw.sum()
    G = grids(views, bins)
    w_max = max(float(d["w"].max()) for d in views)
    m1 = m2 = alea2 = wsum = 0
    for d, g in zip(views, G):
        for k in torch.nonzero(d["w"] > 1e-6 * w_max).flatten().tolist():
            mu, sf, sn = d["mu"][k, :, None, None], d["var_f"][k, :, None, None].sqrt(), d["noise"][k, :, None, None].sqrt()
            nu, w = float(d["nu"][k]), float(d["w"][k])
            r = (nu - 2) / chi2.ppf((np.arange(n_r) + 0.5) / n_r, nu)
            for rr in r / r.mean():
                yh = mu + rr ** 0.5 * (sf * z[:, None] + sn * z[None, :])          # (T, a, e) in EpICL's y
                y = F.icdf(_levels(unwarp(yh.flatten(1), d["wp"][k], bins), g)).view(yh.shape)
                e = (y * zw).sum(-1)                                            # E_e[y | i, k, r, a]
                wr = w / len(r)
                m1, m2 = m1 + wr * (e * zw).sum(-1), m2 + wr * (e ** 2 * zw).sum(-1)
                alea2 = alea2 + wr * ((y ** 2 * zw).sum(-1) - e ** 2).clamp_min(0).mul(zw).sum(-1)
                wsum += wr
    m1, m2, alea2 = m1 / wsum, m2 / wsum, alea2 / wsum
    epi2 = (m2 - m1 ** 2).clamp_min(0)
    s = F.var() / (epi2 + alea2).clamp_min(1e-300)
    return epi2 * s, alea2 * s


def _stack(views: list[dict]) -> tuple[dict, list[int]]:
    """The views' draws as one mixture (weights 1 / M each view), and the view of each draw."""
    keys = [k for k in ("w", "nu", "mu", "var_f", "noise", "wp", "cov") if k in views[0]]
    return {k: torch.cat([v[k] for v in views]) for k in keys}, [i for i, v in enumerate(views) for _ in range(len(v["w"]))]


def mix_sample(views: list[dict], F: QuantileLaw, n: int, noise: bool, bins: int, gen: torch.Generator) -> Tensor:
    """Joint draws (n, T): a view and its draw by weight, a joint draw of that Student-t process in EpICL's y
    (law.sample), each value y_hat mapped to F^-1(G_i(y_hat)) target by target: Kumo's marginals, the view's ranks.
    Not noise: the mean function on Kumo's scale, the noise averaged out after the map (the paper's function draws)."""
    G = grids(views, bins)
    d, view = _stack(views)
    return epi.sample(d, n, noise, bins, gen, icdf=lambda k, y: F.icdf(_levels(y, G[view[k]])))


def mean_quantiles(views: list[dict], F: QuantileLaw, alphas: np.ndarray, bins: int) -> Tensor:
    """Quantiles (T, A) of the posterior of E[y | x] under the copula (law.mean_quantiles through each view's map)."""
    G = grids(views, bins)
    d, view = _stack(views)
    return epi.mean_quantiles(d, alphas, bins, icdf=lambda k, y: F.icdf(_levels(y, G[view[k]])))


def joint_logpdf(views: list[dict], F: QuantileLaw, y: Tensor, bins: int) -> Tensor:
    """log p(y_1, ..., y_T) under the copula (a scalar): Kumo-Tabular's marginal log-densities plus log c(u), u_t =
    F_t(y_t). Each view i matches every label to EpICL's value at the same rank, h_t = G_i,t^-1(u_t), and its copula
    density is c_i = p_i(h) / prod_t g_i,t(h_t), its joint over its marginals (the paper's Eq. lcop); the views'
    copulas are mixed with equal weights. One view of a plain head gives the t copula exactly (warp and scale cancel)."""
    G = grids(views, bins)
    u = F.cdf(y[:, None]).clamp(1e-12, 1 - 1e-12)                                  # (T, 1)
    logc = []
    for d, (e, Gi) in zip(views, G):
        dv = d | {"w": d["w"] / d["w"].sum()}
        if len(d["w"]) == 1:                                                        # one draw: G^-1 exactly
            nu = float(d["nu"][0])
            sc = ((d["var_f"][0] + d["noise"][0]) * (nu - 2) / nu).sqrt()
            s = torch.as_tensor(student.ppf(u[:, 0].numpy(), nu), dtype=sc.dtype)
            h = unwarp((d["mu"][0] + sc * s)[:, None], d["wp"][0], bins)[:, 0]
        else:
            h = _interp(u, Gi, e)[:, 0]                                             # EpICL's value at the rank u
        logc.append(epi.joint_logpdf(dv, h, bins) - epi.marginal_logpdf(dv, h, bins).sum())
    return F.logpdf(y[:, None]).sum() + torch.logsumexp(torch.stack(logc), 0) - np.log(len(views))


def function_cov(views: list[dict], F: QuantileLaw, bins: int) -> Tensor:
    """The function's covariance on Kumo-Tabular's scale (T, T), moment-matched (law.function_cov) with each draw's
    values carried through its view's copula map F^-1(G_i(.)); the views mixed as draws of weight 1 / M each."""
    G = grids(views, bins)
    d, view = _stack(views)
    return epi.function_cov(d, bins, icdf=lambda k, v: F.icdf(_levels(v, G[view[k]])))
