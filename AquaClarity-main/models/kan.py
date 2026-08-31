"""
KAN (Kolmogorov-Arnold Network) layer — self-contained implementation.

Based on the efficient-kan formulation (B-spline basis):
  https://github.com/Blealtan/efficient-kan

A KANLinear layer replaces nn.Linear by learning a univariate spline
function φᵢⱼ for every input-output pair, instead of a single scalar weight.

Forward:
    output[j] = Σᵢ ( base(xᵢ) · base_weight[j,i]
                     + B-spline(xᵢ) · spline_weight[j,i,:] )

where base(x) = SiLU(x)  (residual connection to the linear term).

Usage:
    from models.kan import KANLinear, KAN

    # Single layer:
    layer = KANLinear(in_features=64, out_features=128)
    y = layer(x)   # x shape: (..., 64)  →  y shape: (..., 128)

    # Multi-layer (stacked):
    net = KAN([64, 128, 64])
    y = net(x)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLinear(nn.Module):
    """
    A single KAN linear layer with B-spline activations.

    Args:
        in_features  : number of input features
        out_features : number of output features
        grid_size    : number of spline grid intervals (controls expressiveness)
        spline_order : order of the B-spline (3 = cubic, smoother curves)
        scale_noise  : std of random noise added during initialization
        scale_base   : scaling of the SiLU residual (base) part
        scale_spline : scaling of the spline part
        base_activation : activation applied before the base linear weight
        grid_eps     : blend between uniform and adaptive grid (0=adaptive, 1=uniform)
        grid_range   : initial min/max of the grid
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        base_activation=nn.SiLU,
        grid_eps: float = 0.02,
        grid_range: list = [-1, 1],
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.grid_eps = grid_eps

        # ── Grid ──────────────────────────────────────────────────────
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1) * h
            + grid_range[0]
        ).expand(in_features, -1).contiguous()
        self.register_buffer("grid", grid)  # (in_features, grid_size + 2*spline_order + 1)

        # ── Learnable parameters ───────────────────────────────────────
        self.base_weight   = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))

        self.base_activation = base_activation()

        self._reset_parameters()

    # ──────────────────────────────────────────────────────────────────
    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

        with torch.no_grad():
            # Sample noise at the interior grid points
            nodes = self.grid.T[self.spline_order: -self.spline_order]  # (grid_size+1, in)
            noise = (
                (torch.rand(nodes.size(0), self.in_features, self.out_features) - 0.5)
                * self.scale_noise / self.grid_size
            )
            self.spline_weight.data.copy_(
                self._curve2coeff(nodes, noise)
            )

    # ──────────────────────────────────────────────────────────────────
    def _b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute B-spline basis values for input x.

        Args:
            x: (batch, in_features)
        Returns:
            bases: (batch, in_features, grid_size + spline_order)
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        x = x.unsqueeze(-1)                             # (B, in, 1)
        grid = self.grid                                 # (in, grid_pts)

        # Order-0 basis: indicator functions
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)

        # Recurse up to spline_order
        for k in range(1, self.spline_order + 1):
            left  = (x - grid[:, : -(k + 1)]) / (grid[:, k:-1]     - grid[:, : -(k + 1)]) * bases[:, :, :-1]
            right = (grid[:, k + 1:] - x)      / (grid[:, k + 1:]   - grid[:, 1:(-k)])     * bases[:, :, 1:]
            bases = left + right

        return bases.contiguous()  # (B, in, grid_size + spline_order)

    # ──────────────────────────────────────────────────────────────────
    def _curve2coeff(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Fit spline coefficients to match the curve y at points x via least-squares.

        Args:
            x: (n_pts, in_features)
            y: (n_pts, in_features, out_features)
        Returns:
            coeff: (out_features, in_features, grid_size + spline_order)
        """
        A = self._b_splines(x).transpose(0, 1)  # (in, n_pts, coeff)
        B = y.transpose(0, 1)                    # (in, n_pts, out)
        solution = torch.linalg.lstsq(A, B).solution  # (in, coeff, out)
        return solution.permute(2, 0, 1).contiguous() # (out, in, coeff)

    # ──────────────────────────────────────────────────────────────────
    @property
    def scaled_spline_weight(self) -> torch.Tensor:
        return self.spline_weight * self.spline_scaler.unsqueeze(-1)

    # ──────────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., in_features)  — any leading batch dimensions work
        Returns:
            out: (..., out_features)
        """
        original_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)        # (N, in)

        # SiLU-residual (base) part
        base_out   = F.linear(self.base_activation(x_flat), self.base_weight)

        # B-spline part
        spline_out = F.linear(
            self._b_splines(x_flat).view(x_flat.size(0), -1),          # (N, in*coeff)
            self.scaled_spline_weight.view(self.out_features, -1),      # (out, in*coeff)
        )

        out = base_out + spline_out                                      # (N, out)
        return out.reshape(*original_shape[:-1], self.out_features)

    # ──────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin: float = 0.01):
        """
        Adapt the spline grid to the actual data distribution of x.
        Call this periodically during training for best results.

        Args:
            x: (batch, in_features)
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        # Current spline outputs
        splines = self._b_splines(x).permute(1, 0, 2)   # (in, B, coeff)
        orig_coeff = self.scaled_spline_weight.permute(1, 2, 0)  # (in, coeff, out)
        unred = torch.bmm(splines, orig_coeff).permute(1, 0, 2)  # (B, in, out)

        # Sort x per channel
        x_sorted = torch.sort(x, dim=0)[0]
        idx = torch.linspace(0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device)
        grid_adaptive = x_sorted[idx]  # (grid_size+1, in)

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(self.grid_size + 1, dtype=torch.float32, device=x.device).unsqueeze(1)
            * uniform_step + x_sorted[0] - margin
        )

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        # Extend grid with extra knots on both sides
        grid = torch.cat([
            grid[:1]  - uniform_step * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
            grid,
            grid[-1:] + uniform_step * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
        ], dim=0)

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self._curve2coeff(x, unred))

    # ──────────────────────────────────────────────────────────────────
    def regularization_loss(
        self,
        regularize_activation: float = 1.0,
        regularize_entropy: float = 1.0,
    ) -> torch.Tensor:
        """
        L1 + entropy regularization on spline weights (from the KAN paper).
        Add this to your training loss multiplied by a small weight factor (e.g. 1e-4).
        """
        l1 = self.spline_weight.abs().mean(-1)   # (out, in)
        reg_activation = l1.sum()
        p = l1 / (reg_activation + 1e-8)
        reg_entropy = -(p * (p + 1e-8).log()).sum()
        return regularize_activation * reg_activation + regularize_entropy * reg_entropy


# ══════════════════════════════════════════════════════════════════════════════
class KAN(nn.Module):
    """
    Multi-layer KAN network.

    Args:
        layers_hidden : list of ints, e.g. [64, 128, 64]
                        defines in→hidden→...→out feature sizes
        grid_size     : grid intervals per spline (default 5)
        spline_order  : spline order (default 3, cubic)
        kwargs        : forwarded to each KANLinear layer

    Example:
        net = KAN([3, 64, 64, 3])
        y = net(x)   # x: (..., 3)  →  y: (..., 3)
    """

    def __init__(
        self,
        layers_hidden: list,
        grid_size: int = 5,
        spline_order: int = 3,
        **kwargs,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            KANLinear(in_f, out_f, grid_size=grid_size, spline_order=spline_order, **kwargs)
            for in_f, out_f in zip(layers_hidden[:-1], layers_hidden[1:])
        ])

    def forward(self, x: torch.Tensor, update_grid: bool = False) -> torch.Tensor:
        for layer in self.layers:
            if update_grid:
                layer.update_grid(x.reshape(-1, layer.in_features))
            x = layer(x)
        return x

    def regularization_loss(
        self,
        regularize_activation: float = 1.0,
        regularize_entropy: float = 1.0,
    ) -> torch.Tensor:
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in self.layers
        )
