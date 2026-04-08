import torch.utils.data as tud
import torch
import h5py
import numpy as np
import random
from utils.metrics import para_setting, make_coord

class DatasetFromHdf5_chikusei(tud.Dataset):
    def __init__(self, file_path, factor, istrain=True, trainset_num=None):
        super(DatasetFromHdf5_chikusei, self).__init__()
        dataset = h5py.File(file_path, 'r')
        self.factor = factor
        self.istrain = istrain
        self.GT = dataset.get("GT")
        self.RGB = dataset.get("RGB")
        
        self.total_samples = self.GT.shape[0]
        self.indices = np.arange(self.total_samples)

        if trainset_num is not None and trainset_num < self.total_samples and self.istrain:
            # Randomly sample indices if trainset_num is provided and smaller than total
            np.random.shuffle(self.indices)
            self.num_samples = trainset_num
        else:
            self.num_samples = self.total_samples

    def H_z(self, z, factor, fft_B):
        f = torch.fft.fft2(z, dim=(-2, -1))
        f = torch.stack((f.real, f.imag), -1)
        # -------------------complex multiply-----------------#
        if len(z.shape) == 3:
            ch, h, w = z.shape
            fft_B = fft_B.unsqueeze(0).repeat(ch, 1, 1, 1)
            M = torch.cat(((f[:, :, :, 0] * fft_B[:, :, :, 0] - f[:, :, :, 1] * fft_B[:, :, :, 1]).unsqueeze(3),
                           (f[:, :, :, 0] * fft_B[:, :, :, 1] + f[:, :, :, 1] * fft_B[:, :, :, 0]).unsqueeze(3)), 3)
            Hz = torch.fft.ifft2(torch.complex(M[..., 0], M[..., 1]), dim=(-2, -1))
            x = Hz[:, int(factor // 2) - 1::factor, int(factor // 2) - 1::factor]
        elif len(z.shape) == 4:
            bs, ch, h, w = z.shape
            fft_B = fft_B.unsqueeze(0).unsqueeze(0).repeat(bs, ch, 1, 1, 1)
            M = torch.cat(
                ((f[:, :, :, :, 0] * fft_B[:, :, :, :, 0] - f[:, :, :, :, 1] * fft_B[:, :, :, :, 1]).unsqueeze(4),
                 (f[:, :, :, :, 0] * fft_B[:, :, :, :, 1] + f[:, :, :, :, 1] * fft_B[:, :, :, :, 0]).unsqueeze(4)), 4)
            #Hz = torch.irfft(M, 2, onesided=False)
            Hz = torch.fft.ifft2(torch.complex(M[..., 0],M[..., 1]), dim=(-2, -1))    
            x = Hz[:, :, int(factor // 2)-1::factor, int(factor // 2)-1::factor]
        return x.real

    def __getitem__(self, index):
        true_index = self.indices[index]
        # Load data as numpy arrays to perform numpy-based augmentations
        GT_np = self.GT[true_index, :, :, :].transpose(2, 1, 0) # H, W, C
        RGB_np = self.RGB[true_index, :, :, :].transpose(2, 1, 0) # H, W, C
        
        if self.istrain:
            rotTimes = random.randint(0, 3)
            vFlip    = random.randint(0, 1)
            hFlip    = random.randint(0, 1)

            # Random rotation
            for _ in range(rotTimes):
                GT_np = np.rot90(GT_np)
                RGB_np = np.rot90(RGB_np)

            # Random vertical Flip
            if vFlip == 1:
                GT_np = GT_np[:, ::-1, :].copy()
                RGB_np = RGB_np[:, ::-1, :].copy()

            # Random horizontal Flip
            if hFlip == 1:
                GT_np = GT_np[::-1, :, :].copy()
                RGB_np = RGB_np[::-1, :, :].copy()

        GT = torch.from_numpy(GT_np.copy()).permute(2, 1, 0).float() # C, W, H -> C, H, W
        RGB = torch.from_numpy(RGB_np.copy()).permute(2, 1, 0).float() # C, W, H -> C, H, W

        sz = [GT.shape[1], GT.shape[2]]
        fft_B, fft_BT = para_setting('gaussian_blur', self.factor, sz, 2)
        fft_B = torch.cat((torch.Tensor(np.real(fft_B)).unsqueeze(2), torch.Tensor(np.imag(fft_B)).unsqueeze(2)),2)
        fft_BT = torch.cat((torch.Tensor(np.real(fft_BT)).unsqueeze(2), torch.Tensor(np.imag(fft_BT)).unsqueeze(2)), 2)
        LRHSI = self.H_z(GT.unsqueeze(0), self.factor, fft_B).squeeze(0)
        coord  = make_coord((sz[0], sz[1]), flatten=False)

        return LRHSI, RGB, GT, coord

    def __len__(self):
        return self.num_samples