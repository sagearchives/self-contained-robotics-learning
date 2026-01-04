#!/usr/bin/env python3
"""
Generate Architecture Diagrams
Creates visual comparisons of current vs our approach
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

def create_current_approach_diagram():
    """Create diagram showing traditional supervised approach"""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(5, 9.5, 'Current Supervised Approach', 
            fontsize=18, fontweight='bold', ha='center')
    
    # Boxes
    boxes = [
        (5, 8, 'Robot Observations\n(o₁, o₂, ..., oₜ)', '#90EE90'),
        (5, 6.5, 'Manual Feature\nEngineering', '#FFB6C1'),
        (5, 5, 'Task Labels\n+ Rewards', '#FFD700'),
        (5, 3.5, 'Supervised\nLearning', '#FFA07A'),
        (5, 2, 'Task-Specific\nModel', '#87CEEB'),
    ]
    
    for x, y, text, color in boxes:
        box = FancyBboxPatch((x-1.5, y-0.4), 3, 0.8, 
                             boxstyle="round,pad=0.1", 
                             edgecolor='black', facecolor=color, linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Arrows
    for i in range(len(boxes)-1):
        y1 = boxes[i][1] - 0.5
        y2 = boxes[i+1][1] + 0.5
        arrow = FancyArrowPatch((5, y1), (5, y2),
                               arrowstyle='->', mutation_scale=20, 
                               linewidth=2.5, color='black')
        ax.add_patch(arrow)
    
    # Limitations box
    limitations = [
        '❌ Requires manual labels',
        '❌ Task-specific training',
        '❌ Limited transfer',
        '❌ Data hungry'
    ]
    
    ax.text(1, 4, 'Limitations:', fontsize=12, fontweight='bold', color='red')
    for i, lim in enumerate(limitations):
        ax.text(1, 3.5 - i*0.4, lim, fontsize=10, color='darkred')
    
    plt.tight_layout()
    output_path = '/home/claude/self-contained-robotics-learning/assets/diagrams/current_approach.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Created: {output_path}")
    return output_path

def create_our_approach_diagram():
    """Create diagram showing our temporal consistency approach"""
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11)
    ax.axis('off')
    
    # Title
    ax.text(5, 10.5, 'Our Temporal Consistency Approach', 
            fontsize=18, fontweight='bold', ha='center')
    
    # Boxes
    boxes = [
        (5, 9.5, 'Robot Trajectory\n(o₁, o₂, ..., oₜ)', '#90EE90'),
        (5, 8.2, 'Temporal\nWindowing', '#E6E6FA'),
        (5, 7, 'Temporal Encoder\nfθ (MLP + Attention)', '#87CEEB'),
        (5, 5.8, 'Representations\n(z₁, z₂, ..., zₜ)', '#FFD700'),
        (5, 4, 'Temporal Consistency Loss\nL = -log[exp(sim(zₜ,zₜ₊₁)/τ) / Σⱼexp(sim(zₜ,zⱼ)/τ)]', '#FFA07A'),
        (5, 2.5, 'Task-Agnostic\nRepresentations', '#98FB98'),
    ]
    
    for x, y, text, color in boxes:
        if 'Loss' in text:
            width = 4.5
            height = 1
        else:
            width = 3
            height = 0.8
        
        box = FancyBboxPatch((x-width/2, y-height/2), width, height,
                             boxstyle="round,pad=0.1",
                             edgecolor='black', facecolor=color, linewidth=2)
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=9.5, fontweight='bold')
    
    # Arrows
    arrow_pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    for i, j in arrow_pairs:
        y1 = boxes[i][1] - 0.5
        y2 = boxes[j][1] + 0.5
        arrow = FancyArrowPatch((5, y1), (5, y2),
                               arrowstyle='->', mutation_scale=20,
                               linewidth=2.5, color='black')
        ax.add_patch(arrow)
    
    # Self-supervision arrow
    arrow_self = FancyArrowPatch((6.5, 5.8), (6.5, 4.5),
                                arrowstyle='<->', mutation_scale=15,
                                linewidth=2, color='blue', linestyle='--')
    ax.add_patch(arrow_self)
    ax.text(7.5, 5.1, 'Self-\nSupervision', fontsize=10, color='blue', fontweight='bold')
    
    # Key principle box
    principle_text = 'Key Principle:\nNearby frames → Similar\nDistant frames → Different'
    principle_box = FancyBboxPatch((0.5, 0.5), 3, 1.2,
                                  boxstyle="round,pad=0.1",
                                  edgecolor='darkgreen', facecolor='#FFFFCC', linewidth=2)
    ax.add_patch(principle_box)
    ax.text(2, 1.1, principle_text, ha='center', va='center', 
            fontsize=10, fontweight='bold', color='darkgreen')
    
    # Advantages box
    advantages = [
        '✓ No labels needed',
        '✓ Task-agnostic',
        '✓ Cross-task transfer',
        '✓ Sample efficient'
    ]
    
    ax.text(8.5, 2, 'Advantages:', fontsize=11, fontweight='bold', color='green')
    for i, adv in enumerate(advantages):
        ax.text(8.5, 1.6 - i*0.3, adv, fontsize=9.5, color='darkgreen', fontweight='bold')
    
    plt.tight_layout()
    output_path = '/home/claude/self-contained-robotics-learning/assets/diagrams/our_approach.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Created: {output_path}")
    return output_path

def create_comparison_diagram():
    """Create side-by-side comparison"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Traditional approach (simplified)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis('off')
    ax1.set_title('Traditional Supervised Learning', fontsize=14, fontweight='bold', pad=20)
    
    trad_boxes = [
        (5, 8, 'Data', '#FFB6C1'),
        (5, 6, 'Labels\nRequired', '#FFD700'),
        (5, 4, 'Model', '#87CEEB'),
        (5, 2, 'Task-Specific\nOutput', '#FFA07A'),
    ]
    
    for x, y, text, color in trad_boxes:
        box = FancyBboxPatch((x-1, y-0.4), 2, 0.8,
                             boxstyle="round,pad=0.1",
                             edgecolor='black', facecolor=color, linewidth=2)
        ax1.add_patch(box)
        ax1.text(x, y, text, ha='center', va='center', fontsize=11, fontweight='bold')
    
    for i in range(len(trad_boxes)-1):
        y1 = trad_boxes[i][1] - 0.5
        y2 = trad_boxes[i+1][1] + 0.5
        arrow = FancyArrowPatch((5, y1), (5, y2),
                               arrowstyle='->', mutation_scale=15,
                               linewidth=2, color='black')
        ax1.add_patch(arrow)
    
    # Our approach (simplified)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis('off')
    ax2.set_title('Our Temporal Consistency', fontsize=14, fontweight='bold', pad=20)
    
    our_boxes = [
        (5, 8, 'Trajectory', '#90EE90'),
        (5, 6, 'No Labels\nNeeded', '#98FB98'),
        (5, 4, 'Self-Supervised', '#87CEEB'),
        (5, 2, 'Task-Agnostic\nOutput', '#FFD700'),
    ]
    
    for x, y, text, color in our_boxes:
        box = FancyBboxPatch((x-1, y-0.4), 2, 0.8,
                             boxstyle="round,pad=0.1",
                             edgecolor='black', facecolor=color, linewidth=2)
        ax2.add_patch(box)
        ax2.text(x, y, text, ha='center', va='center', fontsize=11, fontweight='bold')
    
    for i in range(len(our_boxes)-1):
        y1 = our_boxes[i][1] - 0.5
        y2 = our_boxes[i+1][1] + 0.5
        arrow = FancyArrowPatch((5, y1), (5, y2),
                               arrowstyle='->', mutation_scale=15,
                               linewidth=2, color='green')
        ax2.add_patch(arrow)
    
    plt.tight_layout()
    output_path = '/home/claude/self-contained-robotics-learning/assets/diagrams/approach_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Created: {output_path}")
    return output_path

def create_results_summary_chart():
    """Create chart showing results across datasets"""
    import json
    
    # Load results
    results_path = '/home/claude/self-contained-robotics-learning/results/metrics/all_datasets_results.json'
    with open(results_path, 'r') as f:
        all_results = json.load(f)
    
    datasets = list(all_results.keys())
    coherences = [all_results[d]['evaluation']['temporal_coherence'] for d in datasets]
    train_times = [all_results[d]['training']['training_time'] for d in datasets]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Coherence comparison
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars1 = ax1.bar(datasets, coherences, color=colors, edgecolor='black', linewidth=2)
    ax1.set_ylabel('Temporal Coherence', fontsize=12, fontweight='bold')
    ax1.set_title('Representation Quality Across Datasets', fontsize=13, fontweight='bold')
    ax1.set_ylim([0, max(coherences) * 1.2])
    ax1.grid(True, alpha=0.3, axis='y')
    
    for bar, coherence in zip(bars1, coherences):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{coherence:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Training time comparison
    bars2 = ax2.bar(datasets, train_times, color=colors, edgecolor='black', linewidth=2)
    ax2.set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
    ax2.set_title('Computational Efficiency', fontsize=13, fontweight='bold')
    ax2.set_ylim([0, max(train_times) * 1.2])
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, time in zip(bars2, train_times):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{time:.1f}s', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    output_path = '/home/claude/self-contained-robotics-learning/results/figures/dataset_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Created: {output_path}")
    return output_path

def main():
    print("="*70)
    print("GENERATING ARCHITECTURE DIAGRAMS")
    print("="*70)
    print()
    
    paths = []
    paths.append(create_current_approach_diagram())
    paths.append(create_our_approach_diagram())
    paths.append(create_comparison_diagram())
    paths.append(create_results_summary_chart())
    
    print()
    print("="*70)
    print("ALL DIAGRAMS CREATED")
    print("="*70)
    print()
    print("Created diagrams:")
    for path in paths:
        print(f"  - {path}")

if __name__ == '__main__':
    main()
