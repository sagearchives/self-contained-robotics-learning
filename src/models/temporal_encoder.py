"""
Temporal Encoder - Core temporal consistency model
"""
import numpy as np


class TemporalEncoder:
    """
    Encodes robot trajectories using temporal consistency
    
    Architecture:
        Input: (batch, time, features)
        -> Encoder (MLP)
        -> Temporal attention
        -> Output: (batch, time, hidden_dim)
    """
    
    def __init__(self, input_dim, hidden_dim, num_heads=4, learning_rate=0.001):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.lr = learning_rate
        
        # Encoder layers
        self.W_enc1 = np.random.randn(input_dim, hidden_dim) * 0.01
        self.b_enc1 = np.zeros(hidden_dim)
        self.W_enc2 = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.b_enc2 = np.zeros(hidden_dim)
        
        # Attention parameters (simplified)
        self.W_q = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.W_k = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.W_v = np.random.randn(hidden_dim, hidden_dim) * 0.01
        
    def relu(self, x):
        return np.maximum(0, x)
    
    def softmax(self, x, axis=-1):
        """Numerically stable softmax"""
        exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    def encode(self, x):
        """Encode single frame"""
        h1 = self.relu(np.dot(x, self.W_enc1) + self.b_enc1)
        h2 = np.dot(h1, self.W_enc2) + self.b_enc2
        # L2 normalize
        norm = np.linalg.norm(h2, axis=-1, keepdims=True)
        return h2 / (norm + 1e-8)
    
    def temporal_attention(self, embeddings):
        """Apply temporal self-attention"""
        # embeddings: (batch, time, hidden_dim)
        Q = np.dot(embeddings, self.W_q)
        K = np.dot(embeddings, self.W_k)
        V = np.dot(embeddings, self.W_v)
        
        # Attention scores
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(self.hidden_dim)
        attn_weights = self.softmax(scores, axis=-1)
        
        # Apply attention
        output = np.matmul(attn_weights, V)
        return output
    
    def forward(self, trajectory):
        """
        Full forward pass
        
        Args:
            trajectory: (batch, time, input_dim)
        Returns:
            embeddings: (batch, time, hidden_dim)
        """
        batch_size, seq_len, _ = trajectory.shape
        
        # Encode each timestep
        embeddings = np.zeros((batch_size, seq_len, self.hidden_dim))
        for t in range(seq_len):
            embeddings[:, t, :] = self.encode(trajectory[:, t, :])
        
        # Apply temporal attention
        embeddings = self.temporal_attention(embeddings)
        
        return embeddings
