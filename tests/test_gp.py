"""The head's algebra on random head outputs: no weights needed, a second on a laptop CPU."""
import torch

from epicl import gp


def test_posterior_is_row_by_row():
    """A target's posterior is the textbook one given the context, with the jitter on its own variance, and it does not
    depend on the targets predicted with it."""
    torch.manual_seed(0)
    rank, bins, n, T, jit = 32, 8, 40, 12, 1e-5
    hw, ww = gp.widths(rank, bins)
    out = torch.randn(1, T + n, hw + ww)
    out[..., 2] *= 3                                                # amplitudes: some function variances above 1
    y, nu = torch.randn(1, n), torch.tensor(5.0)
    p = gp.posterior(out, y, nu, rank, bins, jit, joint=True)
    q = gp.posterior(out, y, nu, rank, bins, jit)
    assert all(torch.equal(p[k], q[k]) for k in ("mu", "var", "s2")) and torch.equal(p["cov"].diagonal(), p["var"])
    alone = [gp.posterior(torch.cat([out[:, i:i + 1], out[:, T:]], 1), y, nu, rank, bins, jit) for i in range(T)]
    for k in ("mu", "var", "s2"):
        assert torch.allclose(torch.cat([a[k] for a in alone]), q[k], rtol=1e-12, atol=0), k

    m, s, phi, v = (a[0] for a in gp.kvv(out[..., :hw].double(), rank))
    r = gp.warp(y[0, :, None], out[0, T:, hw:], bins)[0][:, 0].double() - m[T:]
    K = gp.kernel(phi, v)
    A = K[T:, T:] + torch.diag(s[T:] ** 2)
    A = A + jit * A.diagonal().mean().clamp_min(1.0) * torch.eye(n)       # the context block: its mean variance
    c = K[:T, :T] - K[:T, T:] @ torch.linalg.solve(A, K[T:, :T])
    f = (nu + r @ torch.linalg.solve(A, r) - 2) / (nu + n - 2)            # the Student-t process's factor
    assert (c.diagonal() > 1).any() and (c.diagonal() < 1).any()
    assert torch.allclose(q["var"], f * (c.diagonal() + (jit + 1e-8) * c.diagonal().clamp_min(1.0)), rtol=1e-9, atol=0)
    assert torch.allclose(q["mu"], m[:T] + K[:T, T:] @ torch.linalg.solve(A, r), rtol=1e-6, atol=1e-6)   # read as float32
    off = ~torch.eye(T, dtype=torch.bool)
    assert torch.allclose(p["cov"][off], (f * c)[off], rtol=1e-8, atol=1e-10)
