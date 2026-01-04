"""Minimal Example"""
import sys
sys.path.insert(0, '..')
from src.models.self_supervised import SelfSupervisedLearner
from src.data.loaders import get_loader

# Load data
loader = get_loader('roboset')
data, _ = loader.load(num_trajectories=20, seq_len=30, feature_dim=64)

# Create model
config = {'input_dim': 64, 'hidden_dim': 48, 'learning_rate': 0.001}
model = SelfSupervisedLearner(config)

# Train
for epoch in range(5):
    loss = model.train_step(data[:10])
    print(f"Epoch {epoch+1}: Loss={loss:.4f}")

print("Training complete")
