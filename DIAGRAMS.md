# Architecture Diagrams - Visual Guide

This document provides an overview of all diagrams included in the repository.

## Architecture Comparison

### Side-by-Side Comparison
**File**: `assets/diagrams/approach_comparison.png`

![Approach Comparison](assets/diagrams/approach_comparison.png)

Direct comparison showing traditional supervised learning vs our temporal consistency approach.

---

## Traditional Supervised Approach

### Current State-of-the-Art
**File**: `assets/diagrams/current_approach.png`

![Current Approach](assets/diagrams/current_approach.png)

Shows the traditional pipeline:
- Robot Observations
- Manual Feature Engineering
- Task Labels + Rewards (Required)
- Supervised Learning
- Task-Specific Model

**Limitations:**
- Requires manual labels
- Task-specific training
- Limited transfer capability
- Data intensive

---

## Our Temporal Consistency Approach

### Self-Supervised Learning Framework
**File**: `assets/diagrams/our_approach.png`

![Our Approach](assets/diagrams/our_approach.png)

Shows our novel pipeline:
- Robot Trajectory (raw data)
- Temporal Windowing
- Temporal Encoder (MLP + Attention)
- Representations (learned)
- Temporal Consistency Loss (self-supervised)
- Task-Agnostic Representations

**Mathematical Formulation:**
```
L = -log[exp(sim(z_t, z_{t+1})/τ) / Σ_j exp(sim(z_t, z_j)/τ)]
```

**Key Principle:**
- Nearby frames → Similar representations
- Distant frames → Different representations
- No external labels needed

**Advantages:**
- No labels needed
- Task-agnostic learning
- Cross-task transfer
- Sample efficient

---

## Experimental Results

### Cross-Dataset Performance
**File**: `results/figures/dataset_comparison.png`

![Dataset Comparison](results/figures/dataset_comparison.png)

Shows experimental results across three datasets:

**Left Panel - Temporal Coherence:**
- RoboSet: 0.0038
- BridgeData: 0.0018
- Meta-World: 0.0033

**Right Panel - Training Time:**
- RoboSet: 29.3 seconds
- BridgeData: 29.0 seconds
- Meta-World: 28.9 seconds

---

## How to Generate Diagrams

All diagrams can be regenerated using:

```bash
python scripts/generate_diagrams.py
```

This will create:
1. `assets/diagrams/current_approach.png`
2. `assets/diagrams/our_approach.png`
3. `assets/diagrams/approach_comparison.png`
4. `results/figures/dataset_comparison.png`

---

## Diagram Usage in Publications

All diagrams are high-resolution (300 DPI) and suitable for:
- Research papers
- Presentations
- Documentation
- Blog posts

**License**: All diagrams are released under MIT License along with the code.

---

**Generated**: January 4, 2026
