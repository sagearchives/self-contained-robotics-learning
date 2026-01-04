"""
Contrastive Loss - Auxiliary contrastive learning losses
"""
import numpy as np


class ContrastiveLoss:
    """
    General contrastive loss implementations
    """
    
    def __init__(self, temperature=0.1):
        self.temperature = temperature
        
    def simclr_loss(self, z1, z2):
        """
        SimCLR-style contrastive loss
        
        Args:
            z1, z2: (batch, dim) - Two views of the same data
        """
        batch_size = z1.shape[0]
        
        # Normalize
        z1_norm = z1 / (np.linalg.norm(z1, axis=1, keepdims=True) + 1e-8)
        z2_norm = z2 / (np.linalg.norm(z2, axis=1, keepdims=True) + 1e-8)
        
        # Concatenate for full batch
        z_all = np.concatenate([z1_norm, z2_norm], axis=0)
        
        # Similarity matrix
        sim_matrix = np.dot(z_all, z_all.T) / self.temperature
        
        # Mask for positive pairs
        mask = np.eye(2 * batch_size, dtype=bool)
        mask[range(batch_size), range(batch_size, 2 * batch_size)] = True
        mask[range(batch_size, 2 * batch_size), range(batch_size)] = True
        
        # Compute loss
        exp_sim = np.exp(sim_matrix)
        exp_sim[np.eye(2 * batch_size, dtype=bool)] = 0  # Remove self-similarity
        
        loss = 0
        for i in range(batch_size):
            # Positive pair i and i+batch_size
            pos_sim = sim_matrix[i, i + batch_size]
            neg_sum = np.sum(exp_sim[i, :])
            loss += -pos_sim + np.log(neg_sum + 1e-8)
        
        return loss / batch_size
    
    def moco_loss(self, query, key, queue):
        """
        MoCo-style momentum contrastive loss
        
        Args:
            query: (batch, dim)
            key: (batch, dim)
            queue: (queue_size, dim) - Negative samples
        """
        batch_size = query.shape[0]
        
        # Normalize
        query_norm = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-8)
        key_norm = key / (np.linalg.norm(key, axis=1, keepdims=True) + 1e-8)
        queue_norm = queue / (np.linalg.norm(queue, axis=1, keepdims=True) + 1e-8)
        
        # Positive logits
        l_pos = np.sum(query_norm * key_norm, axis=1) / self.temperature
        
        # Negative logits
        l_neg = np.dot(query_norm, queue_norm.T) / self.temperature
        
        # Concatenate
        logits = np.concatenate([l_pos[:, np.newaxis], l_neg], axis=1)
        
        # Labels (positives are at index 0)
        loss = 0
        for i in range(batch_size):
            log_sum_exp = np.log(np.sum(np.exp(logits[i, :])) + 1e-8)
            loss += log_sum_exp - logits[i, 0]
        
        return loss / batch_size
    
    def barlow_twins_loss(self, z1, z2, lambda_param=0.005):
        """
        Barlow Twins loss - Redundancy reduction
        
        Args:
            z1, z2: (batch, dim)
            lambda_param: Off-diagonal penalty weight
        """
        batch_size, dim = z1.shape
        
        # Normalize
        z1_norm = (z1 - np.mean(z1, axis=0)) / (np.std(z1, axis=0) + 1e-8)
        z2_norm = (z2 - np.mean(z2, axis=0)) / (np.std(z2, axis=0) + 1e-8)
        
        # Cross-correlation matrix
        c = np.dot(z1_norm.T, z2_norm) / batch_size
        
        # Loss
        on_diag = np.sum((np.diag(c) - 1) ** 2)
        off_diag = np.sum(c ** 2) - np.sum(np.diag(c) ** 2)
        
        loss = on_diag + lambda_param * off_diag
        
        return loss
