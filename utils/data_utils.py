"""
Data loading utilities
"""
import os
import random
import numpy as np
import scipy.io as sio


def loadpath(pathlistfile, shuffle=True):
    """
    Load file paths from a text file
    
    Args:
        pathlistfile: Path to text file containing file names
        shuffle: Whether to shuffle the list
    Returns:
        List of file paths
    """
    with open(pathlistfile, 'r') as fp:
        pathlist = fp.read().splitlines()
    if shuffle:
        random.shuffle(pathlist)
    return pathlist


def load_cave_data(path, file_list):
    """
    Load CAVE dataset
    
    Args:
        path: Root path to dataset
        file_list: List of file names
    Returns:
        HR_HSI: (H, W, 31, N) numpy array
        HR_MSI: (H, W, 3, N) numpy array
    """
    file_num = len(file_list)
    HR_HSI = np.zeros((512, 512, 31, file_num))
    HR_MSI = np.zeros((512, 512, 3, file_num))
    
    for idx, filename in enumerate(file_list):
        # Load HSI
        hsi_path = os.path.join(path, 'HSI', filename + '.mat')
        data = sio.loadmat(hsi_path)
        HR_HSI[:, :, :, idx] = data['hsi']
        
        # Load RGB
        rgb_path = os.path.join(path, 'RGB', filename + '.mat')
        data = sio.loadmat(rgb_path)
        HR_MSI[:, :, :, idx] = data['rgb']
    
    return HR_HSI, HR_MSI


def load_harvard_data(path, file_num):
    """
    Load Harvard dataset
    
    Args:
        path: Root path to dataset
        file_num: Number of files to load
    Returns:
        HR_HSI: (H, W, 31, N) numpy array
        HR_MSI: (H, W, 3, N) numpy array
    """
    HR_HSI = np.zeros((1040, 1392, 31, file_num))
    HR_MSI = np.zeros((1040, 1392, 3, file_num))
    
    for idx in range(file_num):
        file_path = os.path.join(path, f'{idx+1}.mat')
        if not os.path.exists(file_path):
            break
        data = sio.loadmat(file_path)
        HR_HSI[:, :, :, idx] = data['HS']
        HR_MSI[:, :, :, idx] = data['HRMS']
    
    return HR_HSI, HR_MSI


def load_chikusei_data(path, file_list):
    """
    Load Chikusei dataset
    
    Args:
        path: Root path to dataset
        file_list: List of file names
    Returns:
        HR_HSI: (H, W, 128, N) numpy array
        HR_MSI: (H, W, 3, N) numpy array
    """
    file_num = len(file_list)
    HR_HSI = np.zeros((512, 512, 128, file_num))
    HR_MSI = np.zeros((512, 512, 3, file_num))
    
    for idx, filename in enumerate(file_list):
        # Load HSI
        hsi_path = os.path.join(path, 'HSI', f'HSI_{filename}.mat')
        data = sio.loadmat(hsi_path)
        HR_HSI[:, :, :, idx] = data['HSI']
        
        # Load MSI
        msi_path = os.path.join(path, 'MSI', f'MSI_{filename}.mat')
        data = sio.loadmat(msi_path)
        HR_MSI[:, :, :, idx] = data['MSI']
    
    return HR_HSI, HR_MSI

