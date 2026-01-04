"""
Temporal Consistency Loss - Novel consistency loss function
"""
import numpy as np


class TemporalConsistencyLoss:
    """
    Novel temporal consistency loss
    Encourages smooth representation changes over time
    """
    
    def __init__(self, temperature=0.07, margin=0.5):
        self.temperature = temperature
        self.margin = margin
        
    def info_nce_loss(self, embeddings):
        """Standard InfoNCE for temporal consistency"""
        batch_size, seq_len, dim = embeddings.shape
        total_loss = 0
        count = 0
        
        for t in range(seq_len - 1):
            z_t = embeddings[:, t, :]
            z_next = embeddings[:, t + 1, :]
            
            # Positive similarity
            pos_sim = np.sum(z_t * z_next, axis=1) / self.temperature
            
            # Negative similarities
            neg_sims = []
            for k in range(seq_len):
                if k != t and k != t + 1:
                    z_k = embeddings[:, k, :]
                    neg_sim = np.sum(z_t * z_k, axis=1) / self.temperature
                    neg_sims.append(neg_sim)
            
            if neg_sims:
                neg_sims = np.stack(neg_sims, axis=1)
                all_sims = np.concatenate([pos_sim[:, np.newaxis], neg_sims], axis=1)
                log_sum_exp = np.log(np.sum(np.exp(all_sims), axis=1) + 1e-8)
                loss = np.mean(log_sum_exp - pos_sim)
                total_loss += loss
                count += 1
        
        return total_loss / max(count, 1)
    
    def smoothness_loss(self, embeddings):
        """
        Smoothness regularization
        Penalizes abrupt changes in representations
        """
        batch_size, seq_len, dim = embeddings.shape
        
        smoothness = 0
        for t in range(seq_len - 1):
            diff = embeddings[:, t + 1, :] - embeddings[:, t, :]
            smoothness += np.mean(np.sum(diff ** 2, axis=1))
        
        return smoothness / (seq_len - 1)
    
    def triplet_loss(self, embeddings):
        """
        Triplet loss for temporal ordering
        (anchor, positive, negative)
        """
        batch_size, seq_len, dim = embeddings.shape
        total_loss = 0
        count = 0
        
        for t in range(1, seq_len - 1):
            anchor = embeddings[:, t, :]
            positive = embeddings[:, t + 1, :]  # Next frame
            negative = embeddings[:, t - 1, :]  # Previous frame
            
            # Distances
            pos_dist = np.sum((anchor - positive) ** 2, axis=1)
            neg_dist = np.sum((anchor - negative) ** 2, axis=1)
            
            # Triplet loss with margin
            loss = np.maximum(0, pos_dist - neg_dist + self.margin)
            total_loss += np.mean(loss)
            count += 1
        
        return total_loss / max(count, 1)
    
    def compute(self, embeddings, weights={'info_nce': 1.0, 'smoothness': 0.1, 'triplet': 0.5}):
        """
        Compute combined loss
        
        Args:
            embeddings: (batch, time, dim)
            weights: Loss component weights
        Returns:
            total_loss: Weighted combination
            loss_dict: Individual losses
        """
        info_nce = self.info_nce_loss(embeddings)
        smoothness = self.smoothness_loss(embeddings)
        triplet = self.triplet_loss(embeddings)
        
        total_loss = (
            weights['info_nce'] * info_nce +
            weights['smoothness'] * smoothness +
            weights['triplet'] * triplet
        )
        
        loss_dict = {
            'total': float(total_loss),
            'info_nce': float(info_nce),
            'smoothness': float(smoothness),
            'triplet': float(triplet)
        }
        
        return total_loss, loss_dict
