"""
Representation Network
Handles learned representations for downstream tasks
"""
import numpy as np


class RepresentationNetwork:
    """
    Uses learned representations for task execution
    Demonstrates transfer learning capability
    """
    
    def __init__(self, encoder, task_dim=10):
        self.encoder = encoder
        self.task_dim = task_dim
        
        # Task-specific head (linear probe)
        hidden_dim = encoder.hidden_dim
        self.W_task = np.random.randn(hidden_dim, task_dim) * 0.01
        self.b_task = np.zeros(task_dim)
        
    def predict(self, trajectory):
        """
        Make predictions using learned representations
        
        Args:
            trajectory: (batch, time, input_dim)
        Returns:
            predictions: (batch, task_dim)
        """
        # Get representations (frozen encoder)
        embeddings = self.encoder.forward(trajectory)
        
        # Pool over time dimension
        pooled = np.mean(embeddings, axis=1)  # (batch, hidden_dim)
        
        # Task-specific prediction
        predictions = np.dot(pooled, self.W_task) + self.b_task
        
        return predictions
    
    def fine_tune(self, trajectory, targets, num_steps=10, lr=0.001):
        """
        Fine-tune on task-specific data
        
        Args:
            trajectory: (batch, time, input_dim)
            targets: (batch, task_dim)
            num_steps: Number of fine-tuning steps
            lr: Learning rate
        """
        for step in range(num_steps):
            # Forward pass
            predictions = self.predict(trajectory)
            
            # MSE loss
            loss = np.mean((predictions - targets) ** 2)
            
            # Gradient approximation
            delta = 1e-4
            grad_W = np.zeros_like(self.W_task)
            grad_b = np.zeros_like(self.b_task)
            
            # Sample gradients
            for i in range(min(5, self.W_task.size)):
                idx = np.unravel_index(i, self.W_task.shape)
                
                self.W_task[idx] += delta
                pred_plus = self.predict(trajectory)
                loss_plus = np.mean((pred_plus - targets) ** 2)
                self.W_task[idx] -= delta
                
                grad_W[idx] = (loss_plus - loss) / delta
            
            # Update
            self.W_task -= lr * grad_W
            
        return loss
    
    def evaluate_transfer(self, source_data, target_data, target_labels):
        """
        Evaluate transfer learning performance
        
        Returns:
            zero_shot_accuracy: Performance without fine-tuning
            few_shot_accuracy: Performance with minimal fine-tuning
        """
        # Zero-shot evaluation
        zero_shot_preds = self.predict(target_data)
        zero_shot_error = np.mean((zero_shot_preds - target_labels) ** 2)
        
        # Few-shot fine-tuning
        self.fine_tune(target_data[:5], target_labels[:5], num_steps=20)
        
        # Few-shot evaluation
        few_shot_preds = self.predict(target_data)
        few_shot_error = np.mean((few_shot_preds - target_labels) ** 2)
        
        return {
            'zero_shot_error': float(zero_shot_error),
            'few_shot_error': float(few_shot_error),
            'improvement': float((zero_shot_error - few_shot_error) / zero_shot_error * 100)
        }
