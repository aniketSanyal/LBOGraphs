"""
Spherical Transformer of

    Bonev, Rietmann, Paris, Carpentieri, Kurth, "Attention on the Sphere",
    arXiv:2505.11157 (2025)

reimplemented in plain PyTorch after the authors' reference code in
torch-harmonics (BSD-3-Clause, "The torch-harmonics Authors"):
torch_harmonics/examples/models/s2transformer.py, examples/models/_layers.py,
torch_harmonics/attention/, torch_harmonics/disco/, torch_harmonics/filter_basis.py,
and the configuration of examples/model_registry.py used for the paper's
shallow-water experiment:

    s2transformer_sc2_layers4_e128   attention_mode="global"
    s2ntransformer_sc2_layers4_e128  attention_mode="neighborhood"

    embed_dim=128, num_layers=4, num_heads=1, mlp_ratio=2, GELU,
    normalization_layer="instance_norm", pos_embed="spectral",
    encoder_kernel_shape=(5, 4), filter_basis_type="piecewise linear",
    internal grid = data grid downsampled by 2 (Gauss-Legendre), bias=False

Structure (SphericalTransformer.forward):

    DISCO conv encoder (data grid -> internal grid, in -> 128 channels)
    + spectral position embedding (real spherical harmonics, max |.| = 1 per channel)
    4 x block:  x = x + Attn_S2(InstanceNorm(x));  x = x + MLP(InstanceNorm(x))
    decoder: bilinear resampling internal grid -> data grid, DISCO conv 128 -> out

Attention on the sphere (paper Eq. 26-27) is softmax attention whose keys are
weighted by the quadrature weights w_j:

    Attn(x_i) = sum_j exp(q_i.k_j / sqrt(d)) w_j v_j / sum_l exp(q_i.k_l / sqrt(d)) w_l

i.e. ordinary softmax attention with the additive bias log w_j. The
neighborhood variant restricts j to the geodesic disk of radius
theta_cutoff = (7 / sqrt(pi)) * pi / (nlat_internal - 1) around x_i.

Differences from torch-harmonics, all deliberate for this small benchmark grid:
- Every operator is a dense matrix (the grids here have 512 and 2048 points),
  so neighborhood attention is dense attention with the disk as a mask. The
  result is the same as the sparse CUDA kernel's, up to floating point.
- The DISCO filter normalisation is torch-harmonics' default "nodal" mode: each
  basis function is L1-normalised per output point (sum_j |psi_k(x_i, x_j)| w_j = 1;
  torch-harmonics groups by output ring, which is the same by longitude symmetry),
  then the quadrature weights are merged in.
- Bilinear resampling extends the coarse grid with pole values (mean of the
  nearest ring) so that the finer grid's polar rings are interpolated, not
  extrapolated.
Fields are channels-last [batch, n_points, channels], latitude-major, as in
ref_models/sfno.py.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ref_models.sfno import gauss_legendre_grid, real_spherical_harmonics


def _grid(nlat):
    """Gauss-Legendre grid nlat x 2 nlat: colatitudes [nlat], longitudes [nlon],
    flattened xyz [n, 3] and quadrature weights [n] (latitude-major)."""
    theta, phi, weights = gauss_legendre_grid(nlat)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    xyz = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1).reshape(-1, 3)
    return theta, phi, xyz, weights


def _internal_nlat(nlat, scale_factor):
    # torch-harmonics examples: nlat_internal = (nlat - 1) // scale_factor + 1, nlon_internal = nlon // scale_factor
    return (nlat - 1) // scale_factor + 1


# ---------------------------------------------------------------------------
# DISCO convolution
# ---------------------------------------------------------------------------


def _circle_distance(a, b):
    d = np.abs(a - b)
    return np.minimum(d, 2 * np.pi - d)


def piecewise_linear_basis(theta, phi, r_cutoff, kernel_shape):
    """
    torch-harmonics PiecewiseLinearFilterBasis (anisotropic, odd nr): basis 0 is
    a radial hat at the centre; the others are a radial hat on ring r_k times an
    azimuthal hat around phi_k.

    theta, phi: geodesic distance and azimuth of the input points in the frame of
    the output point. Returns values [kernel_size, *theta.shape].
    """
    nr, nphi = kernel_shape
    if nr % 2 != 1:
        raise NotImplementedError("only odd radial kernel sizes (the paper uses (5, 4))")
    kernel_size = (nr // 2) * nphi + nr % 2
    dr = 2 * r_cutoff / (nr + 1)
    dphi = 2 * np.pi / nphi

    values = np.zeros((kernel_size,) + theta.shape)
    inside = theta <= r_cutoff
    for k in range(kernel_size):
        ring = ((k - 1) // nphi + 1) * dr
        centre_phi = ((k - 1) % nphi) * dphi - np.pi
        radial = 1 - np.abs(theta - ring) / dr
        support = inside & (np.abs(theta - ring) <= dr)
        if k > 0:
            angular = 1 - _circle_distance(phi, centre_phi) / dphi
            support &= _circle_distance(phi, centre_phi) <= dphi
            radial = radial * angular
        values[k] = np.where(support, radial, 0.0)
    return np.where(values > 1e-12, values, 0.0)


def disco_cutoff(nlat_in, kernel_shape):
    # examples/models/_layers.py: _compute_cutoff_radius for "piecewise linear" (factor 0.5)
    return (kernel_shape[0] + 1) * 0.5 * math.pi / float(nlat_in - 1)


def disco_tensor(nlat_in, nlat_out, kernel_shape, theta_cutoff):
    """
    Dense DISCO tensor psi [K, n_out, n_in], normalised and with the input
    quadrature weights merged in, so that the convolution is
        y_o(x_i) = sum_c sum_k W[o, c, k] sum_j psi[k, i, j] f_c(x_j).
    """
    _, _, xyz_in, w_in = _grid(nlat_in)
    _, _, xyz_out, _ = _grid(nlat_out)

    # coordinates of every input point in the frame that moves the output point to the north
    # pole (torch-harmonics' passive YZY rotation): z = cos(geodesic distance), azimuth phi
    out_theta = np.arccos(np.clip(xyz_out[:, 2], -1, 1))
    out_phi = np.arctan2(xyz_out[:, 1], xyz_out[:, 0])
    in_theta = np.arccos(np.clip(xyz_in[:, 2], -1, 1))
    in_phi = np.arctan2(xyz_in[:, 1], xyz_in[:, 0])
    alpha = -out_theta[:, None]
    beta = in_phi[None, :] - out_phi[:, None]
    gamma = in_theta[None, :]
    x = np.cos(alpha) * np.cos(beta) * np.sin(gamma) + np.cos(gamma) * np.sin(alpha)
    y = np.sin(beta) * np.sin(gamma)
    z = -np.cos(beta) * np.sin(alpha) * np.sin(gamma) + np.cos(alpha) * np.cos(gamma)
    norm = np.sqrt(x * x + y * y + z * z)
    theta = np.arccos(np.clip(z / norm, -1, 1))
    phi = np.mod(np.arctan2(y / norm, x / norm), 2 * np.pi)

    psi = piecewise_linear_basis(theta, phi, theta_cutoff * (1 + 1e-6), kernel_shape)   # [K, n_out, n_in]
    l1 = (np.abs(psi) * w_in[None, None, :]).sum(-1, keepdims=True)
    psi = psi / (l1 + 1e-9) * w_in[None, None, :]
    return psi


class DiscoConvS2(nn.Module):
    def __init__(self, nlat_in, nlat_out, in_channels, out_channels, kernel_shape=(5, 4), theta_cutoff=None,
                 bias=False):
        super().__init__()
        if theta_cutoff is None:
            theta_cutoff = disco_cutoff(nlat_in, kernel_shape)
        psi = disco_tensor(nlat_in, nlat_out, kernel_shape, theta_cutoff)
        self.kernel_size = psi.shape[0]
        self.register_buffer("psi", torch.as_tensor(psi, dtype=torch.float32))
        # torch-harmonics DiscreteContinuousConv: scale * randn(out, in, K), scale = sqrt(1 / in) times the
        # filter basis' get_init_factors(), which is 1 / sqrt(K) for every basis
        scale = math.sqrt(1.0 / in_channels) / math.sqrt(self.kernel_size)
        self.weight = nn.Parameter(scale * torch.randn(out_channels, in_channels, self.kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):                                   # [B, n_in, C_in] -> [B, n_out, C_out]
        if self.weight.shape[0] < self.weight.shape[1]:
            # mix channels first when that shrinks the tensor (decoder 128 -> 1)
            z = torch.einsum("bjc,ock->bjko", x, self.weight)
            y = torch.einsum("kij,bjko->bio", self.psi, z)
        else:
            z = torch.einsum("kij,bjc->bikc", self.psi, x)
            y = torch.einsum("bikc,ock->bio", z, self.weight)
        return y if self.bias is None else y + self.bias


def bilinear_resample_matrix(nlat_in, nlat_out):
    """[n_out, n_in] bilinear interpolation between Gauss-Legendre grids
    (colatitude x periodic longitude), with pole values = mean of the polar ring."""
    theta_in, phi_in, _, _ = _grid(nlat_in)
    theta_out, phi_out, _, _ = _grid(nlat_out)
    nlon_in = len(phi_in)
    n_in = nlat_in * nlon_in

    # extended colatitudes in ascending order: north pole, rings, south pole; a row of the
    # extended field is a linear combination of input points (gauss_legendre_grid lists the rings
    # from south to north, so they are sorted here)
    ring_order = np.argsort(theta_in)
    ext_theta = np.concatenate([[0.0], theta_in[ring_order], [np.pi]])
    ext_rows = np.zeros((nlat_in + 2, nlon_in, n_in))
    for position, i in enumerate(ring_order):
        for j in range(nlon_in):
            ext_rows[position + 1, j, i * nlon_in + j] = 1.0
    ext_rows[0] = ext_rows[1].mean(axis=0, keepdims=True)          # pole = mean of the nearest ring
    ext_rows[-1] = ext_rows[-2].mean(axis=0, keepdims=True)

    matrix = np.zeros((len(theta_out), len(phi_out), n_in))
    dphi = 2 * np.pi / nlon_in
    for a, t in enumerate(theta_out):
        i1 = min(np.searchsorted(ext_theta, t), len(ext_theta) - 1)
        i0 = i1 - 1
        s = (t - ext_theta[i0]) / (ext_theta[i1] - ext_theta[i0])
        for b, p in enumerate(phi_out):
            j0 = int(np.floor(p / dphi)) % nlon_in
            j1 = (j0 + 1) % nlon_in
            u = p / dphi - np.floor(p / dphi)
            matrix[a, b] = ((1 - s) * ((1 - u) * ext_rows[i0, j0] + u * ext_rows[i0, j1])
                            + s * ((1 - u) * ext_rows[i1, j0] + u * ext_rows[i1, j1]))
    return matrix.reshape(-1, n_in)


# ---------------------------------------------------------------------------
# Attention on the sphere
# ---------------------------------------------------------------------------


class AttentionS2(nn.Module):
    """
    Quadrature-weighted softmax attention on one grid (paper Eq. 26-27).
    theta_cutoff=None: global (AttentionS2); a radius: neighborhood attention
    (NeighborhoodAttentionS2) over the geodesic disk.
    Projections and their initialisation as torch-harmonics (1x1 weights, uniform
    Xavier-type scales; no biases with bias=False as in the paper's configuration).
    """

    def __init__(self, nlat, channels, num_heads=1, theta_cutoff=None, bias=False):
        super().__init__()
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        scale_qk = math.sqrt(6.0 / (channels + channels))
        scale_v = math.sqrt(6.0 / (channels + channels))
        scale_proj = math.sqrt(3.0 / channels)
        uniform = lambda scale: nn.Parameter(scale * (2 * torch.rand(channels, channels) - 1))
        self.q_weights, self.k_weights = uniform(scale_qk), uniform(scale_qk)
        self.v_weights, self.proj_weights = uniform(scale_v), uniform(scale_proj)
        self.q_bias = nn.Parameter(torch.zeros(channels)) if bias else None
        self.v_bias = nn.Parameter(torch.zeros(channels)) if bias else None
        self.proj_bias = nn.Parameter(torch.zeros(channels)) if bias else None

        _, _, xyz, weights = _grid(nlat)
        log_w = np.log(weights) - np.log(weights).max()
        bias_matrix = np.broadcast_to(log_w[None, :], (len(weights), len(weights))).copy()
        if theta_cutoff is not None:
            distance = np.arccos(np.clip(xyz @ xyz.T, -1, 1))
            bias_matrix[distance > theta_cutoff * (1 + 1e-6)] = -np.inf
        self.theta_cutoff = theta_cutoff
        self.register_buffer("attn_bias", torch.as_tensor(bias_matrix, dtype=torch.float32)[None, None])

    def forward(self, x):                                   # [B, N, C] -> [B, N, C]
        B, N, C = x.shape
        heads = lambda t: t.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        q = heads(F.linear(x, self.q_weights, self.q_bias))
        k = heads(F.linear(x, self.k_weights))
        v = heads(F.linear(x, self.v_weights, self.v_bias))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.attn_bias)   # scale 1/sqrt(head_dim)
        out = out.transpose(1, 2).reshape(B, N, C)
        return F.linear(out, self.proj_weights, self.proj_bias)


class InstanceNorm(nn.Module):
    """nn.InstanceNorm2d(C, eps=1e-6, affine=True) for channels-last point fields:
    per sample and channel, over all grid points."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class MLP(nn.Module):
    # examples/models/_layers.py MLP: 1x1 convs, fc1 with bias, fc2 without; normal init, gain 0.5 on fc2
    def __init__(self, channels, hidden, gain=0.5):
        super().__init__()
        self.fc1 = nn.Linear(channels, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, channels, bias=False)
        nn.init.normal_(self.fc1.weight, std=math.sqrt(2.0 / channels))
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=math.sqrt(gain / hidden))
        self.activation = nn.GELU()

    def forward(self, x):
        return self.fc2(self.activation(self.fc1(x)))


class SphericalAttentionBlock(nn.Module):
    def __init__(self, nlat, channels, num_heads=1, mlp_ratio=2.0, attention_mode="neighborhood",
                 theta_cutoff=None, bias=False):
        super().__init__()
        if attention_mode == "neighborhood" and theta_cutoff is None:
            theta_cutoff = (7.0 / math.sqrt(math.pi)) * math.pi / (nlat - 1)
        self.norm0 = InstanceNorm(channels)
        self.self_attn = AttentionS2(nlat, channels, num_heads,
                                     theta_cutoff if attention_mode == "neighborhood" else None, bias)
        self.norm1 = InstanceNorm(channels)
        self.mlp = MLP(channels, int(channels * mlp_ratio))

    def forward(self, x):
        x = x + self.self_attn(self.norm0(x))
        return x + self.mlp(self.norm1(x))


class SphericalTransformer(nn.Module):
    """
    Input [B, n_grid, in_channels] on the Gauss-Legendre grid nlat x 2 nlat,
    output [B, n_grid, out_channels] on the same grid.
    """

    def __init__(self, nlat, in_channels, out_channels, embed_dim=128, num_layers=4, num_heads=1, mlp_ratio=2.0,
                 attention_mode="neighborhood", scale_factor=2, kernel_shape=(5, 4), theta_cutoff=None,
                 residual_prediction=False):
        super().__init__()
        nlat_internal = _internal_nlat(nlat, scale_factor)
        self.residual_prediction = residual_prediction

        self.encoder = DiscoConvS2(nlat, nlat_internal, in_channels, embed_dim, kernel_shape,
                                   theta_cutoff=disco_cutoff(nlat, kernel_shape))

        # spectral position embedding: channel i = real Y_lm with l = floor(sqrt(i)), m = i - l^2 - l,
        # (m < 0: the sine part, which the inverse real SHT of 1j gives with a minus sign),
        # each channel scaled to max |.| = 1 on the internal grid
        lmax = math.isqrt(embed_dim - 1)
        theta, phi, _, _ = _grid(nlat_internal)
        t, p = (a.ravel() for a in np.meshgrid(theta, phi, indexing="ij"))
        Y, _ = real_spherical_harmonics(lmax, t, p)
        Y = Y[:, :embed_dim].copy()
        for i in range(embed_dim):
            l = math.isqrt(i)
            if i - l * l - l < 0:
                Y[:, i] = -Y[:, i]
        Y = Y / np.abs(Y).max(axis=0, keepdims=True)
        self.register_buffer("position_embeddings", torch.as_tensor(Y, dtype=torch.float32)[None])

        self.blocks = nn.ModuleList([
            SphericalAttentionBlock(nlat_internal, embed_dim, num_heads, mlp_ratio, attention_mode, theta_cutoff)
            for _ in range(num_layers)
        ])

        self.register_buffer("upsample", torch.as_tensor(bilinear_resample_matrix(nlat_internal, nlat),
                                                         dtype=torch.float32))
        # decoder cutoff from the coarse grid (DiscreteContinuousDecoder)
        self.decoder = DiscoConvS2(nlat, nlat, embed_dim, out_channels, kernel_shape,
                                   theta_cutoff=disco_cutoff(nlat_internal, kernel_shape))

    def forward(self, x):
        residual = x
        x = self.encoder(x) + self.position_embeddings
        for block in self.blocks:
            x = block(x)
        x = torch.einsum("gn,bnc->bgc", self.upsample, x)
        x = self.decoder(x)
        if self.residual_prediction:
            x = x + residual[..., :x.shape[-1]]
        return x
