def gradient_clipping_algorithm(gradients: np.ndarray, max_norm: float) -> np.ndarray:
    norm = np.linalg.norm(gradients)
    if norm > max_norm:
        gradients = gradients * (max_norm / norm)
    return gradients