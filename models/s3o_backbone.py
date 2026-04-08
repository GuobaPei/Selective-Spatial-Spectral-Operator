"""
S3O Backbone: Spatial-Spectral State Space Model with Progressive Enhancement.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.drop import DropPath
from timm.layers.weight_init import trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
import math


def default_conv(in_channels, out_channels, kernel_size, bias=True):
    """Default convolution with symmetric padding"""
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size//2), bias=bias)


class Upsampler(nn.Sequential):
    """Efficient sub-pixel upsampler for arbitrary scaling factors"""
    def __init__(self, conv, scale, n_feats, bn=False, act=False, bias=True):
        m = []
        if (scale & (scale - 1)) == 0:    # Is scale = 2^n?
            for _ in range(int(math.log(scale, 2))):
                m.append(conv(n_feats, 4 * n_feats, 3, bias))
                m.append(nn.PixelShuffle(2))
                if bn:
                    m.append(nn.BatchNorm2d(n_feats))
                if act == 'relu':
                    m.append(nn.ReLU(True))
                elif act == 'prelu':
                    m.append(nn.PReLU(n_feats))
        elif scale == 3:
            m.append(conv(n_feats, 9 * n_feats, 3, bias))
            m.append(nn.PixelShuffle(3))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if act == 'relu':
                m.append(nn.ReLU(True))
            elif act == 'prelu':
                m.append(nn.PReLU(n_feats))
        else:
            raise NotImplementedError
        super(Upsampler, self).__init__(*m)


class ConvBN(torch.nn.Sequential):
    """Convolution with optional batch normalization"""
    def __init__(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, dilation=1, groups=1, with_bn=True):
        if with_bn:
            super(ConvBN, self).__init__(
                torch.nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups, bias=False),
                torch.nn.BatchNorm2d(out_planes)
            )
        else:
            super(ConvBN, self).__init__(
                torch.nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups, bias=True)
            )


class DSDownsample(nn.Module):
    """
    Depthwise Separable Downsample:
    - Anti-aliasing depthwise conv with stride=2
    - Pointwise conv for channel mixing
    """
    def __init__(self, in_ch, out_ch, k=3, stride=2):
        super().__init__()
        pad = k // 2
        self.dw = nn.Conv2d(in_ch, in_ch, k, stride=stride, padding=pad, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)


class Block(nn.Module):
    """
    S3O Block: Spatial-Spectral State Space Model with Progressive Token Enhancement
    
    Key Components:
    1. Spatial SSM: Row and column scanning for spatial dependencies
    2. Channel SSM: Cross-band spectral dependencies
    3. Progressive Enhancement: Selective refinement of difficult tokens
    """
    def __init__(
        self,
        dim,
        drop_path: float = 0.0,
        H: int = 64,
        W: int = 64,
        N_state_s: int = 32,
        N_state_c: int = 32,
        A_margin: float = 1e-3,
        sel_ratio: float = 0.10,
        sel_groups: int = 4,
        sel_kernel: int = 5,
    ):
        super().__init__()
        self.dim = dim
        self.H = H
        self.W = W
        self.L = H * W
        self.sel_ratio = sel_ratio
        self.sel_groups = sel_groups
        self.sel_kernel = sel_kernel

        # Pre-Norm and Projections
        self.norm1 = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim, bias=True)

        # Stable SSM parameters with margin to ensure negative real part
        self.logA_s = nn.Parameter(torch.zeros(dim, N_state_s))
        self.B_s    = nn.Parameter(0.05 * torch.randn(dim, N_state_s))
        self.C_s    = nn.Parameter(0.05 * torch.randn(dim, N_state_s))
        self.D_s    = nn.Parameter(torch.zeros(dim))
        self.log_dt_s = nn.Parameter(torch.zeros(dim))
        self.A_margin = A_margin

        self.logA_c = nn.Parameter(torch.zeros(dim, N_state_c))
        self.B_c    = nn.Parameter(0.05 * torch.randn(dim, N_state_c))
        self.C_c    = nn.Parameter(0.05 * torch.randn(dim, N_state_c))
        self.D_c    = nn.Parameter(torch.zeros(dim))
        self.log_dt_c = nn.Parameter(torch.zeros(dim))

        # Output head with gating
        self.norm2 = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(dim, dim)

        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        # Row/column fusion gating (initialized to 0.5 after sigmoid)
        self.mix_row = nn.Parameter(torch.zeros(dim))

        # Enhancement head for selected difficult tokens
        self.enhance = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

    def _A_param(self, logA):
        """Ensure A is strictly negative for stability"""
        return -F.softplus(logA) - self.A_margin

    def spatial_ssm(self, x_seq):
        """Spatial SSM with bidirectional row/column scanning"""
        B, L, C = x_seq.shape
        H, W = self.H, self.W
        X = x_seq.transpose(1, 2).reshape(B, C, H, W)

        A = self._A_param(self.logA_s).contiguous()

        # Row-wise scan: B*H sequences of length W
        u_row = X.permute(0, 2, 1, 3).reshape(B * H, C, W).contiguous()
        dt_row = self.log_dt_s.view(1, C, 1).expand(B * H, C, W).contiguous()
        y_row = selective_scan_fn(
            u_row.float(), dt_row.float(), A.float(),
            self.B_s.float(), self.C_s.float(), self.D_s.float(),
            None, None, True
        )
        if not torch.is_tensor(y_row):
            y_row = y_row[0]
        y_row = y_row.view(B, H, C, W).permute(0, 2, 1, 3)

        # Column-wise scan: B*W sequences of length H
        u_col = X.permute(0, 3, 1, 2).reshape(B * W, C, H).contiguous()
        dt_col = self.log_dt_s.view(1, C, 1).expand(B * W, C, H).contiguous()
        y_col = selective_scan_fn(
            u_col.float(), dt_col.float(), A.float(),
            self.B_s.float(), self.C_s.float(), self.D_s.float(),
            None, None, True
        )
        if not torch.is_tensor(y_col):
            y_col = y_col[0]
        y_col = y_col.view(B, W, C, H).permute(0, 2, 3, 1)

        # Adaptive fusion with learnable channel-wise gating
        w = torch.sigmoid(self.mix_row).view(1, C, 1, 1)
        Y = w * y_row + (1.0 - w) * y_col

        return Y.permute(0, 2, 3, 1).reshape(B, L, C).contiguous()

    def channel_ssm(self, x_seq):
        """Channel SSM for cross-band spectral dependencies"""
        B, L, C = x_seq.shape
        u = x_seq.transpose(1, 2).contiguous()
        dt_param = self.log_dt_c.view(1, C, 1).expand(B, C, L).contiguous()
        A = self._A_param(self.logA_c).contiguous()
        y = selective_scan_fn(
            u.float(), dt_param.float(), A.float(),
            self.B_c.float(), self.C_c.float(), self.D_c.float(),
            None, None, True
        )
        if not torch.is_tensor(y):
            y = y[0]
        return y.transpose(1, 2).contiguous()

    @torch.no_grad()
    def _select_topk_indices(self, U_s, U_c):
        """
        Progressive Token Selection based on cross-modal decorrelation
        Selects difficult tokens that have high off-diagonal energy in correlation matrix
        
        Args:
            U_s: Spatial features (B, L, C)
            U_c: Channel features (B, L, C)
        Returns:
            idx: Top-k token indices (B, k)
        """
        B, L, C = U_s.shape
        H, W = self.H, self.W
        ksize = int(self.sel_kernel)
        G = max(1, min(int(self.sel_groups), C))
        
        # Adjust G to be divisible by C
        while C % G != 0 and G > 1:
            G -= 1
        Cg = C // G

        # Reshape to spatial: (B, C, H, W)
        Us = U_s.transpose(1, 2).reshape(B, C, H, W)
        Uc = U_c.transpose(1, 2).reshape(B, C, H, W)

        # Group-wise averaging: (B, G, H, W)
        Us_g = Us.view(B, G, Cg, H, W).mean(dim=2)
        Uc_g = Uc.view(B, G, Cg, H, W).mean(dim=2)

        # Unfold neighborhood: (B, G*K2, L) -> (B, L, K2, G)
        K2 = ksize * ksize
        Us_unf = F.unfold(Us_g, kernel_size=ksize, padding=ksize//2)
        Uc_unf = F.unfold(Uc_g, kernel_size=ksize, padding=ksize//2)
        Us_p = Us_unf.transpose(1, 2).view(B, L, G, K2).transpose(2, 3)
        Uc_p = Uc_unf.transpose(1, 2).view(B, L, G, K2).transpose(2, 3)

        # Center within neighborhood
        Us_p = Us_p - Us_p.mean(dim=2, keepdim=True)
        Uc_p = Uc_p - Uc_p.mean(dim=2, keepdim=True)

        # Symmetric whitening (scale-invariant correlation)
        tau = 1e-6
        Vspa = (Us_p ** 2).mean(dim=2) + tau
        Vspe = (Uc_p ** 2).mean(dim=2) + tau
        Wspa = Vspa.rsqrt().unsqueeze(2)
        Wspe = Vspe.rsqrt().unsqueeze(2)

        Usw = Us_p * Wspa
        Ucw = Uc_p * Wspe

        # Cross-correlation matrix R: (B, L, G, G)
        R = torch.einsum('blkg,blkh->blgh', Usw, Ucw) / float(K2)

        # Off-diagonal energy as difficulty measure
        eps = 1e-6
        E_all  = (R ** 2).sum(dim=(-1, -2)) + eps
        E_diag = (R.diagonal(dim1=-2, dim2=-1) ** 2).sum(-1)
        d_off  = 1.0 - (E_diag / E_all)

        # Select top-k difficult tokens
        k = max(1, int(self.sel_ratio * L))
        idx = torch.topk(d_off, k=k, dim=1, largest=True).indices
        return idx

    def forward(self, x):
        """
        Forward pass with progressive enhancement
        
        Args:
            x: Input features (B, C, H, W)
        Returns:
            Output features (B, C, H, W)
        """
        B, C, H, W = x.shape
        x_seq = x.flatten(2).transpose(1, 2)  # (B, L, C)
        shortcut = x_seq

        # Pre-norm and projection
        x_norm = self.norm1(x_seq)
        x_proj = self.in_proj(x_norm)
        
        # Dual-branch SSM
        U_s = self.spatial_ssm(x_proj)
        U_c = self.channel_ssm(x_proj)
        f_x = (U_s * U_c)

        # Progressive enhancement for difficult tokens
        if self.sel_ratio > 0:
            idx = self._select_topk_indices(U_s, U_c)
            Bsz, L, Cch = f_x.shape
            row = torch.arange(Bsz, device=f_x.device)[:, None]
            x_sel = f_x[row, idx, :]
            x_delta = self.enhance(x_sel)
            delta = torch.zeros_like(f_x)
            delta[row, idx, :] = x_delta
            f_x = f_x + delta

        # Output head with gating
        f_x = self.norm2(f_x)
        gated = self.act(self.gate_proj(f_x)) * f_x
        h_x = self.out_proj(gated)
        out_seq = shortcut + self.drop_path(h_x)
        
        return out_seq.transpose(1, 2).reshape(B, C, H, W)


class S3OBackbone(nn.Module):
    """
    S3O Backbone: Multi-stage SSM backbone with hierarchical feature extraction
    
    Args:
        dim: Base channel dimension
        H, W: Spatial dimensions
        depths: Number of blocks per stage (list)
        drop_path_rate: Stochastic depth rate
    """
    def __init__(self, dim, H=85, W=85, depths=[1,1,1], drop_path_rate=0.0, **kwargs):
        super().__init__()
        self.H = H
        self.W = W
        self.dim = dim
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.stages = nn.ModuleList()
        cur = 0
        current_dim = dim
        current_H, current_W = H, W
        max_out_channels = dim
        
        for i_layer in range(len(depths)):
            # Downsample and increase channels for deeper stages
            if i_layer > 0:
                current_dim = current_dim * 2
                current_H   = current_H  // 2
                current_W   = current_W  // 2
                down_sampler = ConvBN(dim, current_dim, kernel_size=3, stride=2, padding=1)
                dim = current_dim
            else:
                down_sampler = nn.Identity()
            
            # Stack blocks
            blocks = []
            for block_idx in range(depths[i_layer]):
                blocks.append(Block(dim, dpr[cur + block_idx], current_H, current_W))
            
            stage = nn.Sequential(down_sampler, *blocks)
            self.stages.append(stage)
            
            cur += depths[i_layer]
            max_out_channels = max(max_out_channels, dim)
        
        # Channel adapter and upsampler to restore original resolution
        self.channel_adapter = nn.Conv2d(max_out_channels, self.dim, kernel_size=1)
        
        total_scale = 2**(len(depths) - 1)
        if total_scale > 1:
            self.upsampler = Upsampler(default_conv, total_scale, n_feats=self.dim)
        else:
            self.upsampler = nn.Identity()

        self.norm = nn.LayerNorm(self.dim)
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            trunc_normal_(m.weight, std=.02)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        """
        Args:
            x: Token sequence (B, N, C) where N = H*W
        Returns:
            Output token sequence (B, N, C)
        """
        B, N, C = x.shape
        
        H = W = int(N**0.5)
        x_reshaped = x.reshape(B, H, W, C)
        x_input = x_reshaped.permute(0, 3, 1, 2)  # (B, C, H, W)
        
        # Multi-stage processing
        x_processed = x_input
        for stage in self.stages:
            x_processed = stage(x_processed)
        
        # Channel adaptation and upsampling
        current_C = x_processed.shape[1]
        if current_C != self.dim:
            x_processed = self.channel_adapter(x_processed)
        
        x_processed = self.upsampler(x_processed)
        
        # Back to token sequence
        x_output_transposed = x_processed.permute(0, 2, 3, 1)
        x_output = x_output_transposed.reshape(B, N, self.dim)
        
        x_final = self.norm(x_output)
        
        return x_final

