"""
S³O Quick Demo

A simple script to test inference with a trained model on a single image.
"""
import torch
import torch.nn.functional as F
import numpy as np
import scipy.io as sio
import argparse
from models import S3OCaveModel


def load_single_image(hsi_path, rgb_path):
    """
    Load a single HSI-RGB pair
    
    Args:
        hsi_path: Path to .mat file containing HSI (key: 'hsi' or 'HS')
        rgb_path: Path to .mat file containing RGB (key: 'rgb' or 'HRMS')
    Returns:
        hsi: (31, H, W) tensor
        rgb: (3, H, W) tensor
    """
    # Load HSI
    hsi_data = sio.loadmat(hsi_path)
    if 'hsi' in hsi_data:
        hsi = hsi_data['hsi']  # (H, W, 31)
    elif 'HS' in hsi_data:
        hsi = hsi_data['HS']
    else:
        raise ValueError(f"Cannot find 'hsi' or 'HS' in {hsi_path}")
    
    # Load RGB
    rgb_data = sio.loadmat(rgb_path)
    if 'rgb' in rgb_data:
        rgb = rgb_data['rgb']  # (H, W, 3)
    elif 'HRMS' in rgb_data:
        rgb = rgb_data['HRMS']
    else:
        raise ValueError(f"Cannot find 'rgb' or 'HRMS' in {rgb_path}")
    
    # Convert to torch tensors and permute
    hsi = torch.FloatTensor(hsi).permute(2, 0, 1).unsqueeze(0)  # (1, 31, H, W)
    rgb = torch.FloatTensor(rgb).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    
    return hsi, rgb


def apply_degradation_gaussian(hsi, sf=4, sigma=2.0):
    """
    Apply Gaussian blur and downsampling to simulate LR-HSI
    
    Args:
        hsi: (1, C, H, W) tensor
        sf: Scaling factor
        sigma: Gaussian blur sigma
    Returns:
        lr_hsi: (1, C, H/sf, W/sf) tensor
    """
    import cv2
    import data.Pypher as Pypher
    
    _, C, H, W = hsi.shape
    sz = [H, W]
    
    # Generate Gaussian PSF
    psf = np.multiply(cv2.getGaussianKernel(sf, sigma), 
                      (cv2.getGaussianKernel(sf, sigma)).T)
    fft_B = Pypher.psf2otf(psf, sz)
    fft_B = torch.cat((
        torch.Tensor(np.real(fft_B)).unsqueeze(2),
        torch.Tensor(np.imag(fft_B)).unsqueeze(2)
    ), 2)
    
    # Apply blur in Fourier domain
    f = torch.fft.fft2(hsi, dim=(-2, -1))
    f = torch.stack((f.real, f.imag), -1)
    
    fft_B = fft_B.unsqueeze(0).unsqueeze(0).repeat(1, C, 1, 1, 1)
    M = torch.cat((
        (f[:, :, :, :, 0] * fft_B[:, :, :, :, 0] - f[:, :, :, :, 1] * fft_B[:, :, :, :, 1]).unsqueeze(4),
        (f[:, :, :, :, 0] * fft_B[:, :, :, :, 1] + f[:, :, :, :, 1] * fft_B[:, :, :, :, 0]).unsqueeze(4)
    ), 4)
    
    Hz = torch.fft.ifft2(torch.complex(M[..., 0], M[..., 1]), dim=(-2, -1))
    lr_hsi = Hz[:, :, int(sf // 2)-1::sf, int(sf // 2)-1::sf]
    
    return lr_hsi.real


@torch.no_grad()
def run_inference(model, lr_hsi, rgb, sf, device):
    """
    Run super-resolution inference
    
    Args:
        model: S³O model
        lr_hsi: (1, C, H_lr, W_lr) tensor
        rgb: (1, 3, H_hr, W_hr) tensor
        sf: Scaling factor
        device: torch device
    Returns:
        sr_hsi: (1, C, H_hr, W_hr) super-resolved HSI
    """
    model.eval()
    
    lr_hsi = lr_hsi.to(device)
    rgb = rgb.to(device)
    
    # Upsample LR-HSI
    up_lr = F.interpolate(lr_hsi, scale_factor=sf, mode='bicubic', align_corners=False)
    
    # Generate coordinates
    _, _, H, W = rgb.shape
    ys = torch.linspace(-1, 1, steps=H, device=device)
    xs = torch.linspace(-1, 1, steps=W, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    coord = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    
    # Inference
    sr_hsi = model(coord, up_lr, rgb)
    sr_hsi = sr_hsi.clamp(min=0., max=1.)
    
    return sr_hsi


def main(args):
    print("=" * 80)
    print("S³O Demo")
    print("=" * 80)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.checkpoint}...")
    model = S3OCaveModel(
        n_hidden=64,
        mlp_ratio=1,
        out_dim=31,
        H=512,
        W=512,
        spec_dim=16
    ).to(device)
    
    state_dict = torch.load(args.checkpoint, map_location=device)
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params / 1e6:.2f}M")
    
    # Load input images
    print(f"\nLoading images...")
    print(f"  HSI: {args.hsi_path}")
    print(f"  RGB: {args.rgb_path}")
    hsi_gt, rgb = load_single_image(args.hsi_path, args.rgb_path)
    print(f"  HSI shape: {hsi_gt.shape}")
    print(f"  RGB shape: {rgb.shape}")
    
    # Apply degradation to simulate LR-HSI
    print(f"\nApplying degradation (sf={args.sf}, sigma={args.sigma})...")
    lr_hsi = apply_degradation_gaussian(hsi_gt, sf=args.sf, sigma=args.sigma)
    print(f"  LR-HSI shape: {lr_hsi.shape}")
    
    # Run super-resolution
    print(f"\nRunning super-resolution...")
    sr_hsi = run_inference(model, lr_hsi, rgb, args.sf, device)
    print(f"  SR-HSI shape: {sr_hsi.shape}")
    
    # Compute metrics
    if args.compute_metrics:
        from utils.metrics import cal_psnr, compute_sam, compute_ergas, compute_ssim
        
        sr_np = sr_hsi.cpu().squeeze().numpy().transpose(1, 2, 0)
        gt_np = hsi_gt.cpu().squeeze().numpy().transpose(1, 2, 0)
        
        psnr = cal_psnr(sr_np, gt_np)
        ssim = compute_ssim(sr_np, gt_np)
        sam = compute_sam(sr_np, gt_np)
        ergas = compute_ergas(sr_np, gt_np, args.sf)
        
        print(f"\nMetrics:")
        print(f"  PSNR:  {psnr:.4f} dB")
        print(f"  SSIM:  {ssim:.4f}")
        print(f"  SAM:   {sam:.4f} degrees")
        print(f"  ERGAS: {ergas:.4f}")
    
    # Save output
    if args.output:
        print(f"\nSaving output to {args.output}...")
        sr_np = sr_hsi.cpu().squeeze().numpy().transpose(1, 2, 0)
        sio.savemat(args.output, {'SR_HSI': sr_np, 'GT_HSI': hsi_gt.cpu().squeeze().numpy().transpose(1, 2, 0)})
        print("✓ Saved!")
    
    print("\n" + "=" * 80)
    print("Demo completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="S³O Demo")
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--hsi_path', type=str, required=True,
                       help='Path to input HSI .mat file')
    parser.add_argument('--rgb_path', type=str, required=True,
                       help='Path to input RGB .mat file')
    parser.add_argument('--sf', type=int, default=4,
                       help='Scaling factor')
    parser.add_argument('--sigma', type=float, default=2.0,
                       help='Gaussian blur sigma for degradation')
    parser.add_argument('--output', type=str, default='',
                       help='Output path for super-resolved HSI (.mat)')
    parser.add_argument('--compute_metrics', action='store_true',
                       help='Compute and display metrics')
    
    args = parser.parse_args()
    
    main(args)

