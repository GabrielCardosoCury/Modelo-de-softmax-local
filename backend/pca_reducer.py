"""
pca_reducer.py
--------------
Redução de dimensionalidade de embeddings para 2D via PCA (Análise de Componentes Principais).
Implementado com numpy puro (SVD) — sem sklearn ou dependências externas.

Por que PCA?
    Os embeddings softmax vivem em um espaço de 768 dimensões.
    PCA projeta esses vetores nos 2 eixos de maior variância, preservando
    a estrutura de similaridade — chunks semanticamente parecidos ficam próximos.
"""

import numpy as np
from typing import List, Dict, Any


def reduce_to_2d(embeddings: List[List[float]]) -> np.ndarray:
    """
    Reduz matriz de embeddings (N, K) → (N, 2) usando PCA.

    Parâmetros
    ----------
    embeddings : List[List[float]]
        Lista de N vetores de embedding, cada um com K=768 dimensões.

    Retorna
    -------
    np.ndarray, shape (N, 2)
        Coordenadas 2D para visualização.
        Cada linha corresponde ao embedding projetado no plano PC1 × PC2.
    """
    X = np.array(embeddings, dtype=np.float64)  # (N, K)
    N = X.shape[0]

    if N == 0:
        return np.empty((0, 2))

    if N == 1:
        # Apenas um ponto: coloca na origem
        return np.zeros((1, 2))

    # ── Etapa 1: Centralizar (subtrair média por dimensão) ────────────────────
    X_centered = X - X.mean(axis=0)

    # ── Etapa 2: SVD (Decomposição em Valores Singulares) ─────────────────────
    # X_centered = U · S · Vt
    # Vt[0] = 1º componente principal (direção de maior variância)
    # Vt[1] = 2º componente principal
    # Usamos full_matrices=False para eficiência (reduced SVD)
    try:
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    except np.linalg.LinAlgError:
        # Fallback: random projection se SVD falhar
        rng = np.random.default_rng(42)
        projection = rng.standard_normal((X.shape[1], 2))
        return X_centered @ projection

    # ── Etapa 3: Projetar nos 2 primeiros componentes ─────────────────────────
    coords_2d = X_centered @ Vt[:2].T  # (N, 2)

    # ── Etapa 4: Normalizar para escala visual [-1, 1] ────────────────────────
    for col in range(2):
        max_abs = np.abs(coords_2d[:, col]).max()
        if max_abs > 0:
            coords_2d[:, col] /= max_abs

    return coords_2d


def compute_viz_data(embedding_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Recebe a saída de generate_embeddings() e retorna dados prontos para visualização.

    Parâmetros
    ----------
    embedding_results : List[Dict]
        Lista de dicts com 'chunk_id', 'text', 'embedding'.

    Retorna
    -------
    List[Dict]
        Lista de dicts com:
        - chunk_id : int
        - text     : str   — texto completo do chunk
        - x        : float — coordenada PC1
        - y        : float — coordenada PC2
        - word_count : int — número de palavras no chunk
    """
    if not embedding_results:
        return []

    raw_embeddings = [r["embedding"] for r in embedding_results]
    coords = reduce_to_2d(raw_embeddings)

    viz_data = []
    for i, item in enumerate(embedding_results):
        text = item["text"]
        viz_data.append(
            {
                "chunk_id": item["chunk_id"],
                "text": text,
                "x": float(coords[i, 0]),
                "y": float(coords[i, 1]),
                "word_count": len(text.split()),
                "text_preview": text[:120] + ("…" if len(text) > 120 else ""),
            }
        )

    return viz_data
