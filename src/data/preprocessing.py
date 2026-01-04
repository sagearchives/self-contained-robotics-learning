"""Data Preprocessing"""
import numpy as np

def normalize_trajectories(trajectories):
    """Normalize to zero mean, unit variance"""
    mean = np.mean(trajectories, axis=(0, 1))
    std = np.std(trajectories, axis=(0, 1)) + 1e-8
    return (trajectories - mean) / std

def temporal_subsample(trajectories, factor=2):
    """Subsample temporally"""
    return trajectories[:, ::factor, :]

def add_noise(trajectories, noise_level=0.01):
    """Add Gaussian noise"""
    noise = np.random.randn(*trajectories.shape) * noise_level
    return trajectories + noise
