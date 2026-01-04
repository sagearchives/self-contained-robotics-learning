"""Evaluation Metrics"""
import numpy as np

def temporal_coherence(embeddings):
    """Measure temporal coherence"""
    similarities = []
    for b in range(embeddings.shape[0]):
        for t in range(embeddings.shape[1] - 1):
            sim = np.sum(embeddings[b, t] * embeddings[b, t+1])
            similarities.append(sim)
    return np.mean(similarities)

def representation_diversity(embeddings):
    """Measure diversity"""
    flat = embeddings.reshape(-1, embeddings.shape[-1])
    dists = []
    for i in range(min(100, len(flat))):
        for j in range(i+1, min(100, len(flat))):
            dist = np.linalg.norm(flat[i] - flat[j])
            dists.append(dist)
    return np.mean(dists)

def downstream_performance(representations, labels):
    """Measure downstream task performance"""
    # Linear probe accuracy
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression()
    clf.fit(representations[:-10], labels[:-10])
    return clf.score(representations[-10:], labels[-10:])
