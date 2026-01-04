"""Temporal Augmentations"""
import numpy as np

def time_warp(trajectory, warp_factor=1.2):
    """Warp time dimension"""
    seq_len = len(trajectory)
    new_len = int(seq_len * warp_factor)
    indices = np.linspace(0, seq_len-1, new_len).astype(int)
    return trajectory[indices]

def frame_dropout(trajectory, drop_prob=0.1):
    """Randomly drop frames"""
    mask = np.random.random(len(trajectory)) > drop_prob
    return trajectory[mask]

def reverse_time(trajectory):
    """Reverse temporal order"""
    return trajectory[::-1]
