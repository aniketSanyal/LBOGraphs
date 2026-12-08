"""
Heat kernel with additional damped oscillatory terms.

Spectral multiplier of mode i (eigenvalue lambda_i), channels c -> o:

    g_i[c, o] = sum_{r=1}^{R_h} W_r[c, o] exp(-t_r lambda_i)
              + sum_{p=1}^{R_o} exp(-s_p lambda_i) ( A_p[c, o] cos(omega_p lambda_i)
                                                    + B_p[c, o] sin(omega_p lambda_i) )

Operator:

    y(x_v) = sum_u [ sum_i phi_i(x_v) g_i phi_i(x_u) ] m_u f(x_u)

Learnable: heat times t_r (as log t_r), heat weights W_r, frequencies omega_p,
dampings s_p (as log s_p), cos weights A_p and sin weights B_p.

Special cases: diffusion u_t = D Laplace u is one heat term (t = D T, W = 1).
The undamped beam w_tt = -(EI / rho A) Laplace^2 w with w_t(0) = 0 is one
oscillatory term, omega = sqrt(EI / rho A) T, A = 1, B = 0, s = 0.

Drop-in replacement for model.HeatKernel: same constructor arguments plus the
oscillatory ones, and the same interface used by IntegralOperator
(in_channels, out_channels, mass, coefficients, heat_kernel_matrices()).
`coefficients` stacks [W; A; B] in the order of the rows of
`spectral_multipliers()`.
"""

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

ArrayLike = torch.Tensor | np.ndarray


def default_frequencies(eigenvalues: torch.Tensor, n: int) -> torch.Tensor:
    """
    omega_p such that the phase of the first non-constant mode, omega_p * lambda_1,
    is spread linearly over 0.1 ... 1 rad.
    """
    first_nonzero = eigenvalues[eigenvalues > 1e-8][0]
    return torch.linspace(0.1, 1.0, n, dtype=torch.float32) / first_nonzero


class OscillatoryHeatKernel(nn.Module):
    def __init__(
        self,
        eigenvalues: torch.Tensor,
        eigenvectors: torch.Tensor,
        mass: ArrayLike,
        in_channels: int,
        out_channels: int,
        diffusion_times: Sequence[float] | ArrayLike,
        n_oscillatory: int = 6,
        frequencies: Sequence[float] | ArrayLike | None = None,
        initial_damping: float = 1e-4,
        learnable_times: bool = True,
        zero_init_oscillatory: bool = False,
    ):
        super().__init__()
        self.n_modes = eigenvalues.numel()
        self.in_channels = in_channels
        self.out_channels = out_channels

        eigenvalues = torch.as_tensor(eigenvalues, dtype=torch.float32).flatten().clamp_min(0.0)
        self.register_buffer("eigenvalues", eigenvalues)
        self.register_buffer("Phi", torch.as_tensor(eigenvectors, dtype=torch.float32))
        self.register_buffer("mass", torch.as_tensor(mass, dtype=torch.float32))

        # heat part: t_r, as in HeatKernel(learnable_times=...)
        times = torch.as_tensor(diffusion_times, dtype=torch.float32).flatten()
        self.learnable_times = learnable_times
        if learnable_times:
            if (times <= 0).any():
                raise ValueError("learnable diffusion times must start positive")
            self.log_times = nn.Parameter(times.log())
        else:
            self.register_buffer("times", times)
        self.n_heat = times.numel()

        # oscillatory part: omega_p (free sign; the sin weight absorbs it) and s_p >= 0
        self.n_oscillatory = n_oscillatory
        if frequencies is None:
            frequencies = default_frequencies(eigenvalues, n_oscillatory)
        frequencies = torch.as_tensor(frequencies, dtype=torch.float32).flatten()
        if frequencies.numel() != n_oscillatory:
            raise ValueError(f"expected {n_oscillatory} frequencies, got {frequencies.numel()}")
        self.frequencies = nn.Parameter(frequencies.clone())
        self.log_dampings = nn.Parameter(torch.full((n_oscillatory,), float(np.log(initial_damping))))

        self.n_diffusion_scales = self.n_heat + 2 * n_oscillatory

        self.heat_weights = nn.Parameter(torch.empty(self.n_heat, in_channels, out_channels))
        self.cos_weights = nn.Parameter(torch.empty(n_oscillatory, in_channels, out_channels))
        self.sin_weights = nn.Parameter(torch.empty(n_oscillatory, in_channels, out_channels))
        for weights in (self.heat_weights, self.cos_weights, self.sin_weights):
            for index in range(weights.shape[0]):
                nn.init.xavier_uniform_(weights.data[index])
        # zero_init_oscillatory: start as the pure heat kernel (A_p = B_p = 0). The random draws above
        # still happen, so the RNG stream - and every later parameter - matches the random-init model.
        # omega_p and s_p receive no gradient until A_p, B_p move away from zero.
        self.zero_init_oscillatory = zero_init_oscillatory
        if zero_init_oscillatory:
            self.cos_weights.data.zero_()
            self.sin_weights.data.zero_()

    def diffusion_times(self) -> torch.Tensor:
        """Heat times t_r, [R_h]"""
        return self.log_times.exp() if self.learnable_times else self.times

    def dampings(self) -> torch.Tensor:
        """Damping rates s_p of the oscillatory terms, [R_o]"""
        return self.log_dampings.exp()

    @property
    def coefficients(self) -> torch.Tensor:
        """[W; A; B]: [R_h + 2 R_o, C_in, C_out], matching the rows of spectral_multipliers()"""
        return torch.cat([self.heat_weights, self.cos_weights, self.sin_weights], dim=0)

    def spectral_multipliers(self) -> torch.Tensor:
        """
        E[r, k]: rows exp(-t_r lambda_k), then exp(-s_p lambda_k) cos(omega_p lambda_k),
        then exp(-s_p lambda_k) sin(omega_p lambda_k).   [R_h + 2 R_o, m]
        """
        lam = self.eigenvalues[None, :]
        heat = torch.exp(-self.diffusion_times()[:, None] * lam)
        damping = torch.exp(-self.dampings()[:, None] * lam)
        phase = self.frequencies[:, None] * lam
        return torch.cat([heat, damping * torch.cos(phase), damping * torch.sin(phase)], dim=0)

    def heat_kernel_matrices(self) -> torch.Tensor:
        """K[r, v, u] = sum_k Phi[v, k] E[r, k] Phi[u, k],   [R_h + 2 R_o, V, V]"""
        return torch.einsum("vk,rk,uk->rvu", self.Phi, self.spectral_multipliers(), self.Phi)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        """Linear use without the phi gate: [B, V, C_in] -> [B, V, C_out]"""
        f_hat = torch.einsum("vm,bvc,v->bmc", self.Phi, f, self.mass)
        y_hat = torch.einsum("rm,bmc,rco->bmo", self.spectral_multipliers(), f_hat, self.coefficients)
        return torch.einsum("vm,bmo->bvo", self.Phi, y_hat)
