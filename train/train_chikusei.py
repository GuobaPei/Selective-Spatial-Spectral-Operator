"""
S³O Training Script for Chikusei Dataset
S³O: Spatial-Spectral State Space Operator

Usage:
    python train_chikusei.py --sf 8 --epochs 200 --batch_size 32
"""
import os
import sys
import argparse
import time
import logging
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import MultiStepLR
from torch.autograd import Variable
import torch.utils.data as tud
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.Chikusei_Dataset import DatasetFromHdf5_chikusei
from models.s3o_models import S3OChikuseiModel
from utils.metrics import cal_psnr, compute_sam, compute_ergas, compute_ssim
from utils.config import load_dataset_config, get_dataset_root


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def check_and_create_path(save_path, filename=None):
    """Create directory and optional file"""
    os.makedirs(save_path, exist_ok=True)
    if filename:
        file_path = os.path.join(save_path, filename)
        if not os.path.exists(file_path):
            with open(file_path, 'w') as f:
                f.write('')


def set_enhancement_ratio(model, ratio):
    """Set enhancement selection ratio (rho) for all blocks"""
    for module in model.modules():
        if hasattr(module, 'sel_ratio'):
            module.sel_ratio = ratio


def evaluate(opt, model_path, device='cuda'):
    """Evaluate model on test set"""
    test_dataset = DatasetFromHdf5_chikusei(
        getattr(opt, 'test_h5', 'data/Chikusei/test_Chikusei.h5'),
        opt.sf,
        istrain=False
    )
    test_loader = tud.DataLoader(test_dataset, batch_size=1, num_workers=1)
    
    # Get eval dimensions from first sample
    _, _, first_hr, _ = test_dataset[0]
    h_eval, w_eval = first_hr.shape[1], first_hr.shape[2]
    
    # Create model
    model = S3OChikuseiModel(
        n_hidden=64,
        mlp_ratio=1,
        out_dim=128,
        H=h_eval,
        W=w_eval,
        spec_dim=getattr(opt, 'spec_dim', 16)
    ).to(device)
    
    # Load checkpoint
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and list(state.keys())[0].startswith('module.'):
        state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    
    psnr_total = ssim_total = sam_total = ergas_total = 0.
    k = 0
    
    with torch.no_grad():
        for LR, RGB, HR, COORD in test_loader:
            LR, RGB, HR, COORD = LR.to(device), RGB.to(device), HR.to(device), COORD.to(device)
            
            up_LR = F.interpolate(LR, scale_factor=opt.sf, mode='bicubic', align_corners=False)
            out = model(COORD, up_LR, RGB)
            
            result = out.clamp(min=0., max=1.)
            HR = HR.clamp(min=0., max=1.)
            
            pred_np = result.cpu().squeeze().numpy().transpose(1, 2, 0)
            hr_np = HR.cpu().squeeze().numpy().transpose(1, 2, 0)
            
            psnr_total += cal_psnr(pred_np, hr_np)
            ssim_total += compute_ssim(pred_np, hr_np)
            sam_total += compute_sam(pred_np, hr_np)
            ergas_total += compute_ergas(pred_np, hr_np, opt.sf)
            k += 1
    
    return psnr_total / k, ssim_total / k, sam_total / k, ergas_total / k


def main(args):
    # Setup directories
    model_name = 'S3O_Chikusei'
    log_dir = os.path.join(args.log_root, model_name, str(args.sf))
    log_check = os.path.join(log_dir, 'checkpoint')
    log_tb = os.path.join(log_dir, 'tensorboard')
    log_txt = os.path.join(log_dir, 'logs')
    
    check_and_create_path(log_dir)
    check_and_create_path(log_check)
    check_and_create_path(log_tb)
    check_and_create_path(log_txt, f'{model_name}.txt')
    
    # Setup logging
    logger = logging.getLogger("S3O")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(os.path.join(log_txt, f'{model_name}.txt'))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Setup tensorboard
    writer = SummaryWriter(log_tb)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    
    # Set random seed
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    logger.info(f"Random seed: {args.seed}")
    
    # Log arguments
    logger.info("="*80)
    logger.info("Training Configuration")
    logger.info("="*80)
    for arg in vars(args):
        logger.info(f"{arg}: {getattr(args, arg)}")
    logger.info("="*80)
    
    dataset_cfg = load_dataset_config(args.dataset_config)
    train_h5 = get_dataset_root(dataset_cfg, 'chikusei', 'train_h5', 'data/Chikusei/train_Chikusei.h5')
    test_h5 = get_dataset_root(dataset_cfg, 'chikusei', 'test_h5', 'data/Chikusei/test_Chikusei.h5')
    args.train_h5 = str(train_h5)
    args.test_h5 = str(test_h5)

    # Load training data
    logger.info("Loading training data...")
    train_dataset = DatasetFromHdf5_chikusei(
        args.train_h5,
        args.sf,
        istrain=True,
        trainset_num=args.trainset_num
    )
    train_loader = tud.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=1,
        pin_memory=True
    )
    
    # Create model (S³O)
    logger.info("Creating S³O model...")
    model = S3OChikuseiModel(
        n_hidden=64,
        mlp_ratio=1,
        out_dim=128,
        H=args.sizeI,
        W=args.sizeI,
        spec_dim=args.spec_dim
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params / 1e6:.2f}M")
    
    # Loss function
    criterion = nn.L1Loss()
    
    # Optimizer with parameter-wise weight decay
    def build_param_groups(model):
        ssm_keys = ('logA_s', 'B_s', 'C_s', 'D_s', 'log_dt_s', 'logA_c', 'B_c', 'C_c', 'D_c', 'log_dt_c')
        proj_keys = ('in_proj', 'out_proj', 'gate_proj', 'mix_row')
        enhance_key = 'enhance'
        norm_keys = ('norm', 'bn')
        
        no_decay, ssm_params, proj_params, enhance_params, default_params = [], [], [], [], []
        
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n.endswith('.bias') or any(k in n.lower() for k in norm_keys):
                no_decay.append(p)
            elif any(k in n for k in ssm_keys):
                ssm_params.append(p)
            elif enhance_key in n:
                enhance_params.append(p)
            elif any(k in n for k in proj_keys):
                proj_params.append(p)
            else:
                default_params.append(p)
        
        groups = []
        if ssm_params:
            groups.append({'params': ssm_params, 'weight_decay': 1e-3})
        if enhance_params:
            groups.append({'params': enhance_params, 'weight_decay': 5e-4})
        if proj_params:
            groups.append({'params': proj_params, 'weight_decay': 5e-4})
        if default_params:
            groups.append({'params': default_params, 'weight_decay': 1e-4})
        if no_decay:
            groups.append({'params': no_decay, 'weight_decay': 0.0})
        
        return groups
    
    param_groups = build_param_groups(model)
    optimizer = optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    scheduler = MultiStepLR(optimizer, milestones=args.milestones, gamma=args.gamma)
    
    # Progressive enhancement schedule
    warmup_epochs = int(args.epochs * args.sel_warmup)
    rampup_epochs = int(args.epochs * args.sel_ramp)
    
    logger.info(f"Progressive enhancement: warmup={warmup_epochs}, ramp={rampup_epochs}, max_ratio={args.sel_max}")
    
    # Training loop
    best_psnr = 0.
    best_epoch = 0
    
    for epoch in range(args.epochs):
        model.train()
        
        # Calculate current enhancement ratio (rho)
        if epoch < warmup_epochs:
            current_rho = 0.0
        elif epoch < warmup_epochs + rampup_epochs:
            progress = (epoch - warmup_epochs) / rampup_epochs
            current_rho = args.sel_max * progress
        else:
            current_rho = args.sel_max
        
        set_enhancement_ratio(model, current_rho)
        
        epoch_loss = 0.
        start_time = time.time()
        
        # Training
        for LR, RGB, HR, COORD in tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{args.epochs} (ρ={current_rho:.3f})",
            ascii=True
        ):
            LR = Variable(LR).to(device)
            RGB = Variable(RGB).to(device)
            HR = Variable(HR).to(device)
            COORD = Variable(COORD).to(device)
            
            up_LR = F.interpolate(LR, scale_factor=args.sf, mode='bicubic', align_corners=False)
            out = model(COORD, up_LR, RGB)
            loss = criterion(out, HR)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        writer.add_scalar('Loss/train', avg_loss, epoch)
        writer.add_scalar('Enhancement/rho', current_rho, epoch)
        writer.add_scalar('LR/learning_rate', optimizer.param_groups[0]['lr'], epoch)
        
        # Save checkpoint
        save_path = os.path.join(log_check, f'model_{epoch+1:04d}.pth')
        torch.save(model.state_dict(), save_path)
        
        # Evaluation
        if epoch % args.eval_freq == 0:
            psnr, ssim, sam, ergas = evaluate(args, save_path, device)
            
            writer.add_scalar('PSNR/test', psnr, epoch)
            writer.add_scalar('SSIM/test', ssim, epoch)
            
            log_msg = (f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.6f} | "
                      f"PSNR: {psnr:.4f} | SSIM: {ssim:.4f} | "
                      f"SAM: {sam:.4f} | ERGAS: {ergas:.4f} | "
                      f"ρ: {current_rho:.3f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
            logger.info(log_msg)
            print(f"\n{log_msg}")
            
            # Save best model
            if psnr > best_psnr:
                best_psnr = psnr
                best_epoch = epoch
                torch.save(model.state_dict(), os.path.join(log_check, 'BestModel.pth'))
                logger.info(f"✓ New best model! PSNR: {best_psnr:.4f}")
        
        scheduler.step()
        elapsed = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.6f} | Time: {elapsed:.2f}s")
        
        # Remove old checkpoint
        if epoch > 0:
            old_path = os.path.join(log_check, f'model_{epoch:04d}.pth')
            if os.path.exists(old_path):
                os.remove(old_path)
    
    logger.info(f"Training completed! Best PSNR: {best_psnr:.4f} at epoch {best_epoch+1}")
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="S³O Training for Chikusei")
    
    # Data
    parser.add_argument('--sizeI', type=int, default=64, help='Training patch size')
    parser.add_argument('--trainset_num', type=int, default=20000, help='Number of training patches per epoch')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--sf', type=int, default=8, help='Scaling factor')
    
    # Model
    parser.add_argument('--spec_dim', type=int, default=16, help='Spectral dimension for channel SSM')
    
    # Training
    parser.add_argument('--epochs', type=int, default=200, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.0006, help='Learning rate')
    parser.add_argument('--milestones', type=int, nargs='+', default=[50, 100, 150],
                       help='Learning rate decay milestones')
    parser.add_argument('--gamma', type=float, default=0.9, help='Learning rate decay factor')
    parser.add_argument('--seed', type=int, default=24, help='Random seed')
    
    # Progressive enhancement (rho schedule)
    parser.add_argument('--sel_warmup', type=float, default=0.10, help='Enhancement warmup ratio')
    parser.add_argument('--sel_ramp', type=float, default=0.20, help='Enhancement ramp ratio')
    parser.add_argument('--sel_max', type=float, default=0.10, help='Max enhancement selection ratio (rho)')
    
    # Logging
    parser.add_argument('--log_root', type=str, default='./experiments', help='Root directory for logs')
    parser.add_argument('--dataset_config', type=str, default='configs/datasets.yaml', help='Path to dataset config YAML')
    parser.add_argument('--eval_freq', type=int, default=2, help='Evaluation frequency (epochs)')
    
    args = parser.parse_args()
    
    main(args)

