"""Mosaic states: worlds in which every sensor repeats a remembered value on its own.

There is one state per calibration row. In state i the reading of sensor p is the value that this sensor had in row k with
probability A[p, i, k]: exactly this value (share rho) or a value near it, and with a small probability it goes its own way.
Given the state the sensors and the target are independent, so that a state is a product of one-dimensional mixtures with
2n + 1 parts each. Multiplied out, the pool holds n (2n + 1)^P Gaussians; the evidence of a query costs one matrix product per
sensor. An exact repetition is a uniform density on a cell of width h around the remembered value (h is the smallest step
between two different readings of the sensor in the window), so the pool stays an ordinary density and conditioning is exact.
"""
import math
from dataclasses import dataclass, fields
import torch

BROAD = 3.                                                                    # standard deviation of the broad part of a sensor
LOG2PI = math.log(2 * math.pi)


@dataclass
class Mosaic:
    """logw (B, n) log weights of the states; A (B, P, n, n) shares of the remembered rows and free (B, P, n) of the broad part, which add
    up to one; x, rho, var (B, n, P) remembered readings (0 where missing), share of the exact repetitions and variance around them;
    h (B, P) width of the cells; Ay (B, n, n) shares of the remembered targets y (B, n) with ly, vy (B, n, K) log shares and variances."""
    logw: torch.Tensor
    A: torch.Tensor
    free: torch.Tensor
    x: torch.Tensor
    rho: torch.Tensor
    var: torch.Tensor
    h: torch.Tensor
    Ay: torch.Tensor
    y: torch.Tensor
    ly: torch.Tensor
    vy: torch.Tensor

    def map(self, f):
        return Mosaic(*(f(getattr(self, k.name)) for k in fields(self)))

    def evidence(self, qx, qm):
        """Log density of the surviving readings in every state (without the weights of the states): (B, Q, n)."""
        d = qx[:, :, None] - self.x[:, None]; v = self.var[:, None]             # (B, Q, n, P)
        K = (1 - self.rho[:, None]) * torch.exp(-.5 * (d * d / v + LOG2PI + v.log())) + self.rho[:, None] * (d.abs() <= .5 * self.h[:, None, None]) / self.h[:, None, None]
        E = K.permute(0, 3, 1, 2) @ self.A.transpose(-1, -2)                    # (B, P, Q, n)
        q = qx.transpose(1, 2)[..., None]
        E = E + self.free[:, :, None] * torch.exp(-.5 * (q * q / BROAD ** 2 + LOG2PI)) / BROAD
        return (E.clamp_min(1e-30).log() * qm.transpose(1, 2)[..., None]).sum(1)

    def each(self, qx):
        """Log density of every reading on its own in every state: (B, Q, n, P). Summed over the surviving sensors it is evidence()."""
        d = qx[:, :, None] - self.x[:, None]; v = self.var[:, None]; K = (1 - self.rho[:, None]) * torch.exp(-.5 * (d * d / v + LOG2PI + v.log())) + self.rho[:, None] * (d.abs() <= .5 * self.h[:, None, None]) / self.h[:, None, None]
        q = qx.transpose(1, 2)[..., None]; E = K.permute(0, 3, 1, 2) @ self.A.transpose(-1, -2) + self.free[:, :, None] * torch.exp(-.5 * (q * q / BROAD ** 2 + LOG2PI)) / BROAD; return E.clamp_min(1e-30).log().permute(0, 2, 3, 1)

    def answer(self, a):
        """a (B, Q, n): log posterior weights of the states -> log weights, means and variances of the target (B, Q, n K)."""
        w = (torch.logsumexp(a, -1, keepdim=True), torch.softmax(a, -1) @ self.Ay); B, Q, n = a.shape; K = self.ly.shape[-1]
        lw = (w[0] + w[1].clamp_min(1e-30).log())[..., None] + self.ly[:, None]; ex = lambda t: t[:, None].expand(B, Q, n, K).reshape(B, Q, n * K)
        return lw.reshape(B, Q, n * K), ex(self.y[..., None].expand(B, n, K)), ex(self.vy)

    def mean(self):
        """Mean of the target in every state: (B, n)."""
        return (self.Ay @ self.y[..., None])[..., 0]

    def draw(self, i, g):
        """i (B, S): states -> readings of all sensors (B, S, P). Exact repetitions return the remembered value itself."""
        B, S = i.shape; n, P = self.x.shape[1:]; b = torch.arange(B)[:, None]
        p = torch.cat((self.A, self.free[..., None]), -1).transpose(1, 2)[b, i]                                                          # (B, S, P, n + 1)
        k = torch.multinomial(p.reshape(-1, n + 1), 1, generator=g).reshape(B, S, P); own = k == n; k = k.clamp_max(n - 1)
        pick = lambda t: t.gather(1, k); r = lambda: torch.randn(B, S, P, generator=g, dtype=self.x.dtype)
        near = pick(self.x) + pick(self.var).sqrt() * r(); exact = torch.rand(B, S, P, generator=g) < pick(self.rho)
        return torch.where(own, BROAD * r(), torch.where(exact, pick(self.x), near))


def step(sx, sm):
    """Smallest step between two different calibration readings of every sensor: (B, P)."""
    v = torch.where(sm > 0, sx, torch.nan).sort(1).values; d = v[:, 1:] - v[:, :-1]
    return torch.where(d > 1e-6, d, 1e6).amin(1).clamp(1e-3, .05)


def snap(x, b, h):
    """Readings (B, S, P) within half a cell of a remembered value take this value, whether they are real or imagined."""
    c = torch.where(b['sm'].transpose(1, 2) > 0, b['sx'].transpose(1, 2), torch.inf)                                                       # (B, P, n)
    e, i = (x.transpose(1, 2)[..., None] - c[:, :, None]).abs().min(-1)
    return torch.where(e.transpose(1, 2) <= .5 * h[:, None], c.gather(2, i).transpose(1, 2), x)
