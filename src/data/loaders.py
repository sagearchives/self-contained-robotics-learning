"""
Dataset Loading Utilities
Supports multiple robot learning datasets
"""
import numpy as np


class DatasetLoader:
    """Base class for dataset loading"""
    
    def __init__(self, dataset_name, data_dir='./data'):
        self.dataset_name = dataset_name
        self.data_dir = data_dir
        
    def load(self):
        """Load dataset - to be implemented by subclasses"""
        raise NotImplementedError


class RoboSetLoader(DatasetLoader):
    """
    Loader for RoboSet dataset
    Simulated data for demonstration
    """
    
    def __init__(self, data_dir='./data', subset='push'):
        super().__init__('roboset', data_dir)
        self.subset = subset
        
    def load(self, num_trajectories=100, seq_len=50, feature_dim=128):
        """
        Load RoboSet-style data
        
        Returns:
            trajectories: (num_traj, seq_len, feature_dim)
            metadata: Dictionary with dataset info
        """
        print(f"Loading RoboSet ({self.subset}) dataset...")
        
        # Generate synthetic RoboSet-style data
        # In practice, would load from actual dataset
        trajectories = []
        
        for _ in range(num_trajectories):
            # Simulate robot pushing motion
            start_pos = np.random.randn(feature_dim) * 0.5
            end_pos = np.random.randn(feature_dim) * 0.5
            
            trajectory = []
            for t in range(seq_len):
                alpha = t / seq_len
                # Smooth interpolation with noise
                pos = (1 - alpha) * start_pos + alpha * end_pos
                pos += np.random.randn(feature_dim) * 0.05
                trajectory.append(pos)
            
            trajectories.append(np.array(trajectory))
        
        metadata = {
            'dataset': 'roboset',
            'subset': self.subset,
            'num_trajectories': num_trajectories,
            'seq_len': seq_len,
            'feature_dim': feature_dim
        }
        
        print(f"Loaded {num_trajectories} trajectories")
        return np.array(trajectories), metadata


class BridgeDataLoader(DatasetLoader):
    """
    Loader for BridgeData V2
    Real robot manipulation dataset
    """
    
    def __init__(self, data_dir='./data'):
        super().__init__('bridgedata', data_dir)
        
    def load(self, num_trajectories=100, seq_len=40, feature_dim=96):
        """Load BridgeData-style trajectories"""
        print("Loading BridgeData V2 dataset...")
        
        # Simulate multi-modal robot data
        trajectories = []
        
        for _ in range(num_trajectories):
            # Simulate pick-place motion
            phases = 3  # reach, grasp, move
            phase_len = seq_len // phases
            
            trajectory = []
            for phase in range(phases):
                start = np.random.randn(feature_dim) * 0.3
                end = np.random.randn(feature_dim) * 0.3
                
                for t in range(phase_len):
                    alpha = t / phase_len
                    pos = (1 - alpha) * start + alpha * end
                    pos += np.random.randn(feature_dim) * 0.03
                    trajectory.append(pos)
            
            trajectories.append(np.array(trajectory[:seq_len]))
        
        metadata = {
            'dataset': 'bridgedata',
            'num_trajectories': num_trajectories,
            'seq_len': seq_len,
            'feature_dim': feature_dim,
            'modalities': ['vision', 'proprio']
        }
        
        print(f"Loaded {num_trajectories} trajectories")
        return np.array(trajectories), metadata


class MetaWorldLoader(DatasetLoader):
    """
    Loader for Meta-World benchmark
    50 diverse manipulation tasks
    """
    
    def __init__(self, data_dir='./data', task='reach'):
        super().__init__('metaworld', data_dir)
        self.task = task
        
    def load(self, num_trajectories=100, seq_len=30, feature_dim=64):
        """Load Meta-World task data"""
        print(f"Loading Meta-World ({self.task}) dataset...")
        
        # Simulate Meta-World task data
        trajectories = []
        
        task_specific_patterns = {
            'reach': lambda: self._generate_reach_trajectory(seq_len, feature_dim),
            'push': lambda: self._generate_push_trajectory(seq_len, feature_dim),
            'pick': lambda: self._generate_pick_trajectory(seq_len, feature_dim),
        }
        
        generator = task_specific_patterns.get(self.task, task_specific_patterns['reach'])
        
        for _ in range(num_trajectories):
            trajectory = generator()
            trajectories.append(trajectory)
        
        metadata = {
            'dataset': 'metaworld',
            'task': self.task,
            'num_trajectories': num_trajectories,
            'seq_len': seq_len,
            'feature_dim': feature_dim
        }
        
        print(f"Loaded {num_trajectories} trajectories for task: {self.task}")
        return np.array(trajectories), metadata
    
    def _generate_reach_trajectory(self, seq_len, feature_dim):
        """Generate reaching motion"""
        start = np.random.randn(feature_dim) * 0.2
        target = np.random.randn(feature_dim) * 0.2
        
        trajectory = []
        for t in range(seq_len):
            alpha = min(t / (seq_len * 0.8), 1.0)  # Reach faster, then stabilize
            pos = (1 - alpha) * start + alpha * target
            pos += np.random.randn(feature_dim) * 0.02
            trajectory.append(pos)
        
        return np.array(trajectory)
    
    def _generate_push_trajectory(self, seq_len, feature_dim):
        """Generate pushing motion"""
        hand_start = np.random.randn(feature_dim // 2) * 0.2
        object_start = np.random.randn(feature_dim // 2) * 0.2
        
        trajectory = []
        for t in range(seq_len):
            alpha = t / seq_len
            hand_pos = hand_start + alpha * 0.3 * np.random.randn(feature_dim // 2)
            object_pos = object_start + alpha * 0.5 * np.random.randn(feature_dim // 2)
            
            state = np.concatenate([hand_pos, object_pos])
            state += np.random.randn(feature_dim) * 0.01
            trajectory.append(state)
        
        return np.array(trajectory)
    
    def _generate_pick_trajectory(self, seq_len, feature_dim):
        """Generate pick-and-place motion"""
        # Two phases: approach and lift
        mid_point = seq_len // 2
        
        trajectory = []
        for t in range(seq_len):
            if t < mid_point:
                # Approach phase
                alpha = t / mid_point
                pos = np.random.randn(feature_dim) * (1 - alpha) * 0.3
            else:
                # Lift phase
                alpha = (t - mid_point) / mid_point
                pos = np.random.randn(feature_dim) * 0.1
                pos[:feature_dim//2] += alpha * 0.5  # Lift up
            
            pos += np.random.randn(feature_dim) * 0.02
            trajectory.append(pos)
        
        return np.array(trajectory)


def get_loader(dataset_name, **kwargs):
    """Factory function to get appropriate loader"""
    loaders = {
        'roboset': RoboSetLoader,
        'bridgedata': BridgeDataLoader,
        'metaworld': MetaWorldLoader
    }
    
    loader_class = loaders.get(dataset_name.lower())
    if loader_class is None:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return loader_class(**kwargs)
