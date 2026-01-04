"""
Self-Supervised Learning Module
Implements the complete self-contained learning framework
"""
import numpy as np
from .temporal_encoder import TemporalEncoder


class SelfSupervisedLearner:
    """
    Self-supervised learning using temporal consistency
    No labels, rewards, or external supervision required
    """
    
    def __init__(self, config):
        self.config = config
        self.encoder = TemporalEncoder(
            input_dim=config['input_dim'],
            hidden_dim=config['hidden_dim'],
            learning_rate=config['learning_rate']
        )
        
    def compute_temporal_loss(self, embeddings, temperature=0.07):
        """Temporal consistency loss (InfoNCE)"""
        batch_size, seq_len, dim = embeddings.shape
        total_loss = 0
        count = 0
        
        for t in range(seq_len - 1):
            # Anchor: current frame
            z_anchor = embeddings[:, t, :]
            # Positive: next frame
            z_pos = embeddings[:, t + 1, :]
            
            # Positive similarity
            pos_sim = np.sum(z_anchor * z_pos, axis=1) / temperature
            
            # Negative similarities
            neg_sims = []
            for k in range(seq_len):
                if abs(k - t) > 1:  # Exclude anchor and positive
                    z_neg = embeddings[:, k, :]
                    neg_sim = np.sum(z_anchor * z_neg, axis=1) / temperature
                    neg_sims.append(neg_sim)
            
            if neg_sims:
                neg_sims = np.stack(neg_sims, axis=1)
                all_sims = np.concatenate([pos_sim[:, np.newaxis], neg_sims], axis=1)
                log_sum_exp = np.log(np.sum(np.exp(all_sims), axis=1))
                loss = np.mean(log_sum_exp - pos_sim)
                total_loss += loss
                count += 1
        
        return total_loss / max(count, 1)
    
    def train_step(self, batch):
        """Single training step"""
        # Forward pass
        embeddings = self.encoder.forward(batch)
        
        # Compute loss
        loss = self.compute_temporal_loss(embeddings)
        
        # Gradient approximation and update (simplified)
        # In practice, would use backpropagation
        delta = 1e-4
        for param_name in ['W_enc1', 'W_enc2']:
            param = getattr(self.encoder, param_name)
            grad = np.zeros_like(param)
            
            # Sample gradient estimates
            indices = np.random.choice(param.size, min(10, param.size), replace=False)
            for idx in indices:
                flat_idx = np.unravel_index(idx, param.shape)
                
                param[flat_idx] += delta
                emb_plus = self.encoder.forward(batch)
                loss_plus = self.compute_temporal_loss(emb_plus)
                param[flat_idx] -= delta
                
                grad[flat_idx] = (loss_plus - loss) / delta
            
            param -= self.encoder.lr * grad
        
        return loss
    
    def get_representations(self, trajectory):
        """Extract learned representations"""
        return self.encoder.forward(trajectory)
