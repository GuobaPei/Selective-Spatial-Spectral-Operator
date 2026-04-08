"""
S³O: Spectral Super-Resolution via State Space Models

Main model architecture combining:
- Multi-scale spatial pyramid for feature extraction
- SSM-based encoder for spatial-spectral modeling  
- Lightweight implicit neural representation head for reconstruction

"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.weight_init import trunc_normal_
from .s3o_backbone import S3OBackbone

ACTIVATION = {
    'gelu': nn.GELU,
    'tanh': nn.Tanh,
    'sigmoid': nn.Sigmoid,
    'relu': nn.ReLU,
    'leaky_relu': nn.LeakyReLU(0.1),
    'softplus': nn.Softplus,
    'ELU': nn.ELU,
    'silu': nn.SiLU
}


class ChannelAttention(nn.Module):
    """Channel attention module with max and average pooling"""
    def __init__(self, in_planes):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        mid = max(1, in_planes // 4)
        self.fc1 = nn.Conv2d(in_planes, mid, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(mid, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpaPyBlock(nn.Module):
    """
    Spatial Pyramid Block for multi-scale feature extraction
    Combines 1x, 1/2x, and 1/4x scale features with learnable gating
    """
    def __init__(self, inchannels, outchannels, bias=True):
        super(SpaPyBlock, self).__init__()
        
        # Multi-scale feature pyramid: 1x + 1/2x + 1/4x
        self.scale1 = nn.Sequential(
            nn.Conv2d(inchannels, inchannels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(inchannels),
            nn.GELU()
        )
        self.scale1_2 = nn.Sequential(
            nn.Conv2d(inchannels, inchannels, 3, 2, 1, bias=False),  # stride=2 downsample
            nn.BatchNorm2d(inchannels),
            nn.GELU()
        )
        self.scale1_4 = nn.Sequential(
            nn.Conv2d(inchannels, inchannels, 3, 4, 1, bias=False),  # stride=4 downsample
            nn.BatchNorm2d(inchannels),
            nn.GELU()
        )
        
        self.channel = ChannelAttention(inchannels*3)
        self.out = nn.Sequential(
            nn.Conv2d(inchannels*3, outchannels, kernel_size=3, stride=1, padding=1, groups=1, bias=bias),
            nn.GELU()
        )
        
        # Learnable weights for multi-scale fusion
        self.gamma_low2 = nn.Parameter(torch.tensor(0.1))
        self.gamma_low4 = nn.Parameter(torch.tensor(0.05))
        
        # Skip connection projection
        if inchannels != outchannels:
            self.skip_proj = nn.Conv2d(inchannels, outchannels, kernel_size=1, bias=bias)
        else:
            self.skip_proj = nn.Identity()

    def forward(self, x):
        y1 = self.scale1(x)
        y2 = nn.functional.interpolate(self.scale1_2(x), scale_factor=2.0, mode='bilinear', align_corners=False)
        y3 = nn.functional.interpolate(self.scale1_4(x), scale_factor=4.0, mode='bilinear', align_corners=False)
        
        # Weighted concatenation
        y = torch.cat((y1, self.gamma_low2 * y2, self.gamma_low4 * y3), dim=1)
        y = self.channel(y) * y
        y = self.out(y)
        
        return y + self.skip_proj(x)


class MLP(nn.Module):
    """Multi-layer perceptron with optional residual connections"""
    def __init__(self, n_input, n_hidden, n_output, n_layers=1, act='gelu', res=True):
        super(MLP, self).__init__()

        if act in ACTIVATION.keys():
            act = ACTIVATION[act]
        else:
            raise NotImplementedError
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.n_layers = n_layers
        self.res = res
        self.linear_pre = nn.Sequential(nn.Linear(n_input, n_hidden), act())
        self.linear_post = nn.Linear(n_hidden, n_output)
        self.linears = nn.ModuleList([nn.Sequential(nn.Linear(n_hidden, n_hidden), act()) for _ in range(n_layers)])

    def forward(self, x):
        x = self.linear_pre(x)
        for i in range(self.n_layers):
            if self.res:
                x = self.linears[i](x) + x
            else:
                x = self.linears[i](x)
        x = self.linear_post(x)
        return x


class ImplicitHead(nn.Module):
    """
    Lightweight convolutional reconstruction head
    Uses depthwise-separable convolutions for efficient reconstruction
    
    Args:
        in_channels: Input feature channels
        out_dim: Output spectral bands
        hidden: Hidden dimension
        n_layers: Number of layers (unused, kept for compatibility)
        act: Activation function
    """
    def __init__(self, in_channels, out_dim=1, hidden=128, n_layers=1, act='gelu', coord_dim=16):
        super().__init__()
        if act in ACTIVATION.keys():
            act_cls = ACTIVATION[act]
        else:
            raise NotImplementedError
        
        # Conv1x1 -> DWConv3x3 -> Conv1x1
        self.proj = nn.Conv2d(in_channels, hidden, kernel_size=1, bias=True)
        self.act = act_cls()
        self.dw = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=True)
        self.pw = nn.Conv2d(hidden, out_dim, kernel_size=1, bias=True)

    def forward(self, feat_hw, coord_hw=None):
        """
        Args:
            feat_hw: Input features (B, H, W, C)
            coord_hw: Optional coordinates (unused)
        Returns:
            Output: (B, out_dim, H, W)
        """
        x = feat_hw.permute(0, 3, 1, 2)  # (B, C, H, W)
        x = self.act(self.proj(x))
        x = self.act(self.dw(x))
        y = self.pw(x)
        return y


class S3OEncoderBlock(nn.Module):
    """
    SSM-based encoder block with LayerScale residual connections
    
    Args:
        hidden_dim: Hidden dimension
        act: Activation function
        mlp_ratio: MLP expansion ratio
        last_layer: Whether this is the last layer (for head attachment)
        out_dim: Output dimension
        H, W: Spatial dimensions
        depths: Depth configuration for S3OBackbone
        spec_dim: Spectral dimension (unused, kept for compatibility)
    """
    def __init__(
        self,
        hidden_dim: int,
        act='gelu',
        mlp_ratio=1,
        last_layer=True,
        out_dim=1,
        H=85,
        W=85,
        depths=None,
        spec_dim=16,
    ):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        
        # S3OBackbone: SSM-based spatial-spectral modeling
        if depths:
            self.ssm = S3OBackbone(
                dim=hidden_dim, H=H, W=W, depths=depths, 
                drop_path_rate=0.1
            )
        else:
            self.ssm = S3OBackbone(
                dim=hidden_dim, H=H, W=W, 
                drop_path_rate=0.1
            )
        
        self.ln_2 = nn.LayerNorm(hidden_dim)
        
        # SSM architecture doesn't need large expansion ratio
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, 
                      n_layers=0, res=False, act=act)
        
        # LayerScale: learnable scaling factors for residual branches
        self.gamma1 = nn.Parameter(torch.ones(hidden_dim) * 1e-6)
        self.gamma2 = nn.Parameter(torch.ones(hidden_dim) * 1e-6)

        if self.last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx):
        """
        Args:
            fx: Input token sequence (B, N, C)
        Returns:
            Output token sequence (B, N, C) or (B, N, out_dim) if last_layer
        """
        # LayerNorm + SSM with LayerScale residual
        res_ssm = self.ssm(self.ln_1(fx))
        fx = fx + self.gamma1 * res_ssm
        
        # MLP branch with LayerScale residual
        res_mlp = self.mlp(self.ln_2(fx))
        fx = fx + self.gamma2 * res_mlp
        
        if self.last_layer:
            return self.mlp2(self.ln_3(fx))
        else:
            return fx


class S3OCaveModel(nn.Module):
    """
    S3O model for CAVE dataset (31 bands, 512x512)
    
    Args:
        n_hidden: Hidden dimension
        act: Activation function
        mlp_ratio: MLP expansion ratio
        out_dim: Number of output spectral bands
        H, W: Spatial dimensions
        spec_dim: Spectral dimension (unused, kept for compatibility)
    """
    def __init__(
        self,
        n_hidden=64,
        act='gelu', 
        mlp_ratio=1,
        out_dim=1,
        H=85,
        W=85,
        spec_dim=16,
    ):
        super(S3OCaveModel, self).__init__()
        self.H = H
        self.W = W
        self.out_dim = out_dim

        guide_dim = 128 
        hsi_dim = 3   # RGB channels
        msi_dim = 31  # HSI bands
        
        # Multi-scale spatial pyramid feature extraction
        self.spa1 = SpaPyBlock(hsi_dim + msi_dim, guide_dim)
        
        # Feature preprocessing MLP
        self.preprocess = MLP(guide_dim, n_hidden * 2, n_hidden, 
                             n_layers=0, res=False, act=act)

        # SSM-based encoder block
        self.block = S3OEncoderBlock(
            hidden_dim=n_hidden,
            act=act,
            mlp_ratio=mlp_ratio,
            out_dim=n_hidden,
            H=H,
            W=W,
            last_layer=False,
            spec_dim=spec_dim
        )
        
        # Lightweight reconstruction head
        self.recon = ImplicitHead(
            in_channels=n_hidden, 
            out_dim=out_dim, 
            hidden=int(n_hidden * 1.5), 
            n_layers=1, 
            act=act
        )
        
        self.initialize_weights()

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, up_LR, RGB):
        """
        Args:
            x: Coordinates (unused, kept for compatibility)
            up_LR: Upsampled LR-HSI (B, 31, H, W)
            RGB: HR-MSI (B, 3, H, W)
        Returns:
            Reconstructed HR-HSI (B, 31, H, W)
        """
        # Feature extraction from concatenated inputs
        fx = torch.cat((up_LR, RGB), 1) 
        fx = self.spa1(fx)
        B, C, H, W = fx.shape

        # Token sequence processing
        fx_seq = fx.permute(0, 2, 3, 1).reshape(B, -1, C)
        fx_tok = self.preprocess(fx_seq)
        fx_tok = self.block(fx_tok)
        feat_hw = fx_tok.view(B, H, W, -1)

        # Generate coordinates (for compatibility, not used in current head)
        ys = torch.linspace(-1, 1, steps=H, device=feat_hw.device)
        xs = torch.linspace(-1, 1, steps=W, device=feat_hw.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        coord = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, H, W, 2)

        # Reconstruction with residual connection
        out = self.recon(feat_hw, coord)
        return out + up_LR


class S3OHarvardModel(nn.Module):
    """
    S3O model for Harvard dataset (31 bands, 1040x1392)
    Uses stacked encoder blocks for larger images
    
    Args:
        n_layers: Number of encoder blocks
        n_hidden: Hidden dimension
        act: Activation function
        mlp_ratio: MLP expansion ratio
        out_dim: Number of output spectral bands
        H, W: Spatial dimensions
        spec_dim: Spectral dimension (unused, kept for compatibility)
    """
    def __init__(
        self,
        n_layers=1,
        n_hidden=64,
        act='gelu',
        mlp_ratio=1,
        out_dim=1,
        H=85,
        W=85,
        spec_dim=16,
    ):
        super(S3OHarvardModel, self).__init__()
        self.H = H
        self.W = W
        self.out_dim = out_dim

        guide_dim = 96
        hsi_dim = 3
        msi_dim = 31
        
        # Multi-scale spatial pyramid feature extraction
        self.spa1 = SpaPyBlock(hsi_dim + msi_dim, guide_dim)
        
        # Feature preprocessing MLP
        self.preprocess = MLP(guide_dim, n_hidden * 2, n_hidden, 
                             n_layers=0, res=False, act=act)

        # Stacked SSM-based encoder blocks
        self.blocks = nn.ModuleList([
            S3OEncoderBlock(
                hidden_dim=n_hidden,
                act=act,
                mlp_ratio=mlp_ratio,
                out_dim=n_hidden,
                H=H,
                W=W,
                last_layer=(_ == n_layers - 1),
                spec_dim=spec_dim
            )
            for _ in range(n_layers)
        ])
        
        # Reconstruction head
        self.recon = ImplicitHead(
            in_channels=n_hidden, 
            out_dim=out_dim, 
            hidden=max(128, n_hidden * 2), 
            n_layers=2, 
            act=act
        )
        
        self.initialize_weights()

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, up_LR, RGB):
        """
        Args:
            x: Coordinates (unused, kept for compatibility)
            up_LR: Upsampled LR-HSI (B, 31, H, W)
            RGB: HR-MSI (B, 3, H, W)
        Returns:
            Reconstructed HR-HSI (B, 31, H, W)
        """
        fx = torch.cat((up_LR, RGB), 1) 
        fx = self.spa1(fx)
        B, C, H, W = fx.shape
        
        # Token sequence processing
        fx_seq = fx.permute(0, 2, 3, 1).reshape(B, -1, C)
        fx_tok = self.preprocess(fx_seq)

        for block in self.blocks:
            fx_tok = block(fx_tok)

        feat_hw = fx_tok.view(B, H, W, -1)
        
        # Generate coordinates
        ys = torch.linspace(-1, 1, steps=H, device=feat_hw.device)
        xs = torch.linspace(-1, 1, steps=W, device=feat_hw.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        coord = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, H, W, 2)

        out = self.recon(feat_hw, coord)
        return out + up_LR


class S3OChikuseiModel(nn.Module):
    """
    S3O model for Chikusei dataset (128 bands, 512x512)
    Uses hierarchical depths for multi-scale processing
    
    Args:
        n_hidden: Hidden dimension
        act: Activation function
        mlp_ratio: MLP expansion ratio
        out_dim: Number of output spectral bands
        H, W: Spatial dimensions
        depths: Depth configuration for hierarchical processing
        spec_dim: Spectral dimension (unused, kept for compatibility)
    """
    def __init__(
        self,
        n_hidden=64,
        act='gelu',
        mlp_ratio=1,
        out_dim=1,
        H=64,
        W=64,
        depths=None,
        spec_dim=16,
    ):
        super(S3OChikuseiModel, self).__init__()
        self.H = H
        self.W = W
        self.out_dim = out_dim

        guide_dim = 96
        hsi_dim = 3
        msi_dim = 128  # Chikusei has 128 bands
        
        # Multi-scale spatial pyramid feature extraction
        self.spa1 = SpaPyBlock(hsi_dim + msi_dim, guide_dim)
        
        # Feature preprocessing MLP
        self.preprocess = MLP(guide_dim, n_hidden * 2, n_hidden, 
                             n_layers=0, res=False, act=act)

        # SSM-based encoder block with hierarchical depths
        self.blocks = S3OEncoderBlock(
            hidden_dim=n_hidden,
            act=act,
            mlp_ratio=mlp_ratio,
            out_dim=n_hidden,
            H=H,
            W=W,
            depths=depths, 
            last_layer=False,
            spec_dim=spec_dim
        )
        
        # Lightweight reconstruction head
        self.recon = ImplicitHead(
            in_channels=n_hidden, 
            out_dim=out_dim, 
            hidden=int(n_hidden * 1.5), 
            n_layers=1, 
            act=act
        )
        
        self.initialize_weights()

    def initialize_weights(self):
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, up_LR, RGB):
        """
        Args:
            x: Coordinates (unused, kept for compatibility)
            up_LR: Upsampled LR-HSI (B, 128, H, W)
            RGB: HR-MSI (B, 3, H, W)
        Returns:
            Reconstructed HR-HSI (B, 128, H, W)
        """
        fx = torch.cat((up_LR, RGB), 1) 
        fx = self.spa1(fx)
        B, C, H, W = fx.shape

        # Token sequence processing
        fx_seq = fx.permute(0, 2, 3, 1).reshape(B, -1, C)
        fx_tok = self.preprocess(fx_seq)
        fx_tok = self.blocks(fx_tok)
        feat_hw = fx_tok.view(B, H, W, -1)

        # Generate coordinates
        ys = torch.linspace(-1, 1, steps=H, device=feat_hw.device)
        xs = torch.linspace(-1, 1, steps=W, device=feat_hw.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        coord = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, H, W, 2)

        out = self.recon(feat_hw, coord)
        return out + up_LR



