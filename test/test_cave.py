"""
S³O Test Script for CAVE Dataset
S³O: Spatial-Spectral State Space Operator

Usage:
    python test_cave.py --checkpoint path/to/BestModel.pth --sf 4 --save_results
"""
import os
import sys
import argparse
import time
import numpy as np
import scipy.io as sio

import torch
import torch.nn.functional as F
import torch.utils.data as tud
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.CAVE_Dataset import cave_dataset
from models.s3o_models import S3OCaveModel
from utils.metrics import cal_psnr, compute_sam, compute_ergas, compute_ssim
from utils.data_utils import loadpath, load_cave_data
from utils.config import load_dataset_config, get_dataset_root


def test(args):
    """
    Test S³O model on CAVE dataset
    
    Args:
        args: Command line arguments
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    dataset_cfg = load_dataset_config(args.dataset_config)
    test_root = get_dataset_root(dataset_cfg, 'cave', 'test_root', 'data/CAVE/Test')

    
    # Load test data
    print("Loading test data...")
    data_path = str(test_root)
    test_file_list = loadpath(os.path.join(data_path, 'Test.txt'), shuffle=False)
    test_HR_HSI, test_HR_MSI = load_cave_data(data_path, test_file_list)
    
    class TestOpt:
        pass
    opt = TestOpt()
    opt.sf = args.sf
    opt.sizeI = 512
    opt.kernel_type = 'gaussian_blur'
    opt.data_path = data_path
    opt.testset_num = len(test_file_list)
    
    test_dataset = cave_dataset(opt, test_HR_HSI, test_HR_MSI, istrain=False)
    test_loader = tud.DataLoader(test_dataset, batch_size=1, num_workers=1)
    
    # Create model
    print("Creating S³O model...")
    model = S3OCaveModel(
        n_hidden=64,
        mlp_ratio=1,
        out_dim=31,
        H=512, W=512,
        spec_dim=args.spec_dim
    ).to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    
    state = torch.load(args.checkpoint, map_location=device)
    if isinstance(state, dict) and list(state.keys())[0].startswith('module.'):
        state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params / 1e6:.2f}M")
    
    # Create output directory
    if args.save_results:
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"Results will be saved to: {args.output_dir}")
    
    # Testing
    print("\n" + "="*80)
    print(f"Testing S³O on CAVE at scale ×{args.sf}")
    print("="*80)
    
    psnr_list, ssim_list, sam_list, ergas_list = [], [], [], []
    time_list = []
    
    with torch.no_grad():
        for idx, (LR, RGB, HR, COORD) in enumerate(tqdm(test_loader, desc="Testing")):
            LR, RGB, HR, COORD = LR.to(device), RGB.to(device), HR.to(device), COORD.to(device)
            
            # Inference
            start_time = time.time()
            up_LR = F.interpolate(LR, scale_factor=args.sf, mode='bicubic', align_corners=False)
            out = model(COORD, up_LR, RGB)
            inference_time = time.time() - start_time
            
            # Clamp results
            result = out.clamp(min=0., max=1.)
            HR = HR.clamp(min=0., max=1.)
            
            # Convert to numpy
            pred_np = result.cpu().squeeze().numpy().transpose(1, 2, 0)
            hr_np = HR.cpu().squeeze().numpy().transpose(1, 2, 0)
            
            # Calculate metrics
            psnr = cal_psnr(pred_np, hr_np)
            ssim = compute_ssim(pred_np, hr_np)
            sam = compute_sam(pred_np, hr_np)
            ergas = compute_ergas(pred_np, hr_np, args.sf)
            
            psnr_list.append(psnr)
            ssim_list.append(ssim)
            sam_list.append(sam)
            ergas_list.append(ergas)
            time_list.append(inference_time)
            
            # Print per-image results
            if args.verbose:
                print(f"Image {idx+1}: PSNR={psnr:.4f}, SSIM={ssim:.4f}, SAM={sam:.4f}, ERGAS={ergas:.4f}, Time={inference_time:.4f}s")
            
            # Save results
            if args.save_results:
                # Prepare data for saving
                lr_up_np = up_LR.cpu().squeeze().numpy().transpose(1, 2, 0)
                rgb_np = RGB.cpu().squeeze().numpy().transpose(1, 2, 0)
                
                mat_path = os.path.join(args.output_dir, f'result_{idx:02d}.mat')
                sio.savemat(mat_path, {
                    'pred': pred_np,
                    'gt': hr_np,
                    'lr': lr_up_np,
                    'rgb': rgb_np,
                    'psnr': psnr,
                    'ssim': ssim,
                    'sam': sam,
                    'ergas': ergas
                })
    
    # Print summary statistics
    print("\n" + "="*80)
    print("Test Results Summary")
    print("="*80)
    print(f"Dataset: CAVE (×{args.sf})")
    print(f"Number of images: {len(psnr_list)}")
    print(f"Average PSNR:  {np.mean(psnr_list):.4f} ± {np.std(psnr_list):.4f}")
    print(f"Average SSIM:  {np.mean(ssim_list):.4f} ± {np.std(ssim_list):.4f}")
    print(f"Average SAM:   {np.mean(sam_list):.4f} ± {np.std(sam_list):.4f}")
    print(f"Average ERGAS: {np.mean(ergas_list):.4f} ± {np.std(ergas_list):.4f}")
    print(f"Average Time:  {np.mean(time_list):.4f} ± {np.std(time_list):.4f} s")
    print("="*80)
    
    # Save summary to file
    if args.save_results:
        summary_path = os.path.join(args.output_dir, 'summary.txt')
        with open(summary_path, 'w') as f:
            f.write(f"S³O Test Results on CAVE\n")
            f.write(f"{'='*80}\n")
            f.write(f"Scale factor: ×{args.sf}\n")
            f.write(f"Checkpoint: {args.checkpoint}\n")
            f.write(f"Number of images: {len(psnr_list)}\n\n")
            f.write(f"Average PSNR:  {np.mean(psnr_list):.4f} ± {np.std(psnr_list):.4f}\n")
            f.write(f"Average SSIM:  {np.mean(ssim_list):.4f} ± {np.std(ssim_list):.4f}\n")
            f.write(f"Average SAM:   {np.mean(sam_list):.4f} ± {np.std(sam_list):.4f}\n")
            f.write(f"Average ERGAS: {np.mean(ergas_list):.4f} ± {np.std(ergas_list):.4f}\n")
            f.write(f"Average Time:  {np.mean(time_list):.4f} ± {np.std(time_list):.4f} s\n")
            f.write(f"\nPer-image results:\n")
            for idx in range(len(psnr_list)):
                f.write(f"Image {idx+1}: PSNR={psnr_list[idx]:.4f}, SSIM={ssim_list[idx]:.4f}, "
                       f"SAM={sam_list[idx]:.4f}, ERGAS={ergas_list[idx]:.4f}\n")
        print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="S³O Testing for CAVE")
    
    # Model
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--spec_dim', type=int, default=16, help='Spectral dimension for channel SSM')
    
    # Test settings
    parser.add_argument('--sf', type=int, default=4, help='Scaling factor')
    parser.add_argument('--save_results', action='store_true', help='Save prediction results to .mat files')
    parser.add_argument('--dataset_config', type=str, default='configs/datasets.yaml', help='Path to dataset config YAML')
    parser.add_argument('--output_dir', type=str, default='./test_results/cave', help='Output directory for results')
    parser.add_argument('--verbose', action='store_true', help='Print per-image results')
    
    args = parser.parse_args()
    
    test(args)

