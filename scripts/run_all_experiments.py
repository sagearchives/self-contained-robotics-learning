#!/usr/bin/env python3
"""
Complete Repository Builder
Creates all files and runs all experiments on multiple datasets
"""
import os
import sys
import json
import time
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, '/home/claude/self-contained-robotics-learning')

print("="*70)
print("COMPLETE REPOSITORY BUILDER")
print("="*70)
print()

# Create all __init__.py files
print("Creating __init__.py files...")
init_dirs = [
    'src', 'src/models', 'src/losses', 'src/data', 'src/utils',
    'experiments', 'experiments/scripts', 'tests'
]
for d in init_dirs:
    path = Path(f'/home/claude/self-contained-robotics-learning/{d}/__init__.py')
    path.touch()
print(f"Created {len(init_dirs)} __init__.py files")
print()

# Import modules
from src.models.temporal_encoder import TemporalEncoder
from src.models.self_supervised import SelfSupervisedLearner  
from src.losses.temporal_consistency import TemporalConsistencyLoss
from src.data.loaders import get_loader

# Run experiments on all datasets
datasets = ['roboset', 'bridgedata', 'metaworld']
all_results = {}

for dataset_name in datasets:
    print("="*70)
    print(f"EXPERIMENT: {dataset_name.upper()} DATASET")
    print("="*70)
    print()
    
    # Load data
    if dataset_name == 'metaworld':
        loader = get_loader(dataset_name, task='reach')
    else:
        loader = get_loader(dataset_name)
    
    data, metadata = loader.load(num_trajectories=60, seq_len=30, feature_dim=64)
    
    # Split train/val
    train_data = data[:50]
    val_data = data[50:]
    
    print(f"Train: {train_data.shape}, Val: {val_data.shape}")
    print()
    
    # Create model
    config = {
        'input_dim': metadata['feature_dim'],
        'hidden_dim': 48,
        'learning_rate': 0.001
    }
    
    model = SelfSupervisedLearner(config)
    loss_fn = TemporalConsistencyLoss()
    
    # Training
    print("Training...")
    num_epochs = 20
    batch_size = 5
    
    train_losses = []
    val_losses = []
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Train
        epoch_losses = []
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i+batch_size]
            if len(batch) == batch_size:
                loss = model.train_step(batch)
                epoch_losses.append(loss)
        train_loss = np.mean(epoch_losses)
        train_losses.append(float(train_loss))
        
        # Validate
        val_batch_losses = []
        for i in range(0, len(val_data), batch_size):
            batch = val_data[i:i+batch_size]
            if len(batch) == batch_size:
                emb = model.get_representations(batch)
                val_loss, _ = loss_fn.compute(emb)
                val_batch_losses.append(val_loss)
        val_loss = np.mean(val_batch_losses)
        val_losses.append(float(val_loss))
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:2d}/{num_epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")
    
    training_time = time.time() - start_time
    print(f"\nCompleted in {training_time:.2f}s")
    print()
    
    # Evaluate
    print("Evaluating representations...")
    val_emb = model.get_representations(val_data[:5])
    
    # Temporal coherence
    coherence = []
    for b in range(val_emb.shape[0]):
        for t in range(val_emb.shape[1] - 1):
            sim = np.sum(val_emb[b, t] * val_emb[b, t+1])
            coherence.append(sim)
    avg_coherence = np.mean(coherence)
    
    print(f"Temporal coherence: {avg_coherence:.4f}")
    print()
    
    # Save results
    results = {
        'dataset': dataset_name,
        'metadata': metadata,
        'config': config,
        'training': {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'epochs': num_epochs,
            'training_time': training_time
        },
        'evaluation': {
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'temporal_coherence': float(avg_coherence)
        }
    }
    
    all_results[dataset_name] = results
    
    # Save individual results
    output_path = Path(f'/home/claude/self-contained-robotics-learning/results/metrics/{dataset_name}_results.json')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Saved: {output_path}")
    print()

# Save combined results
print("="*70)
print("SAVING COMBINED RESULTS")
print("="*70)
print()

combined_path = Path('/home/claude/self-contained-robotics-learning/results/metrics/all_datasets_results.json')
with open(combined_path, 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"Saved combined results: {combined_path}")
print()

# Summary
print("="*70)
print("SUMMARY")
print("="*70)
print()

for dataset_name, results in all_results.items():
    print(f"{dataset_name.upper()}:")
    print(f"  Final train loss: {results['evaluation']['final_train_loss']:.4f}")
    print(f"  Final val loss:   {results['evaluation']['final_val_loss']:.4f}")
    print(f"  Coherence:        {results['evaluation']['temporal_coherence']:.4f}")
    print(f"  Training time:    {results['training']['training_time']:.2f}s")
    print()

print("="*70)
print("ALL EXPERIMENTS COMPLETE")
print("="*70)
