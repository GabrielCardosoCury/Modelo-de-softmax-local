"""
softmax_engine.py
-----------------
Implementação local do Softmax, seguindo a fórmula:
    σ(z)_i = e^{z_i} / Σ_{j=1}^{K} e^{z_j}

Inclui estabilidade numérica (subtraindo o máximo antes do exp)
"""

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    """
    Aplica softmax em um vetor 1-D.

    Parâmetros
    ----------
    z : np.ndarray
        Vetor de logits (scores brutos), shape (K,)

    Retorna
    -------
    np.ndarray
        Distribuição de probabilidade, shape (K,)
        Os valores somam 1.0 e cada valor está em (0, 1).
    """
    # Estabilidade numérica: subtrai o máximo (evita overflow em exp)
    z_shifted = z - np.max(z)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z)


def batch_softmax(Z: np.ndarray) -> np.ndarray:
    """
    Aplica softmax em lote de vetores.

    Parâmetros
    ----------
    Z : np.ndarray
        Matriz de logits, shape (N, K), onde N = número de chunks

    Retorna
    -------
    np.ndarray
        Matriz de embeddings softmax, shape (N, K)
    """
    # Subtrai o máximo por linha para estabilidade
    Z_shifted = Z - Z.max(axis=1, keepdims=True)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / exp_Z.sum(axis=1, keepdims=True)
