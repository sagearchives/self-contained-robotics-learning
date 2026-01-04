"""Result Visualization"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot_training_curves(train_losses, val_losses, save_path):
    """Plot training curves"""
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_embeddings_tsne(embeddings, save_path):
    """Plot t-SNE of embeddings"""
    from sklearn.manifold import TSNE
    flat = embeddings.reshape(-1, embeddings.shape[-1])
    tsne = TSNE(n_components=2)
    emb_2d = tsne.fit_transform(flat[:500])
    
    plt.figure(figsize=(8, 8))
    plt.scatter(emb_2d[:, 0], emb_2d[:, 1], alpha=0.5)
    plt.title('t-SNE of Learned Representations')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
