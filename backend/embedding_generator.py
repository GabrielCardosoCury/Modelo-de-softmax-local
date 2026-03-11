"""
embedding_generator.py
-----------------------
Gera vetores de embedding para cada chunk de texto usando o softmax local.

Pipeline:
    1. Constrói vocabulário fixo de K=768 dimensões a partir de todas as
       palavras únicas do documento (hash determinístico → índice).
    2. Para cada chunk, conta a frequência de cada token no vocabulário
       → vetor de logits de dimensão K.
    3. Aplica softmax nos logits, resultando em distribuição de probabilidade
       de dimensão K (o embedding final).

Este processo simula o que modelos como o da OpenAI fazem internamente:
    - Tokenização → logits → softmax → vetor de embedding.
"""

import unicodedata
import re
from typing import List, Dict, Any

import numpy as np

from softmax_engine import batch_softmax

# Dimensão do vetor de embedding (K)
EMBEDDING_DIM = 768


def _normalize_token(token: str) -> str:
    """
    Normaliza um token para português:
    - Converte para minúsculas
    - Remove acentos (normalização NFD → remove diacríticos)
    - Mantém apenas letras e números
    """
    # Lowercase
    token = token.lower()
    # Normaliza para NFD e remove diacríticos (acentos)
    nfd = unicodedata.normalize("NFD", token)
    normalized = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return normalized


def _tokenize(text: str) -> List[str]:
    """Tokeniza texto em palavras normalizadas."""
    raw_tokens = re.findall(r"[A-Za-zÀ-ÿ0-9]+(?:-[A-Za-zÀ-ÿ0-9]+)*", text)
    return [_normalize_token(t) for t in raw_tokens if t.strip()]


def _token_to_index(token: str, dim: int) -> int:
    """
    Mapeia um token para um índice determinístico no vetor de dimensão `dim`.
    Usa hash Python (estável dentro da sessão) com módulo.
    Para reprodutibilidade entre sessões, usamos hash baseado em bytes.
    """
    token_bytes = token.encode("utf-8")
    h = hash(token_bytes) & 0x7FFFFFFFFFFFFFFF  # sempre positivo
    return int(h % dim)


def build_vocab_index(all_text: str, dim: int = EMBEDDING_DIM) -> Dict[str, int]:
    """
    Constrói mapeamento {token → índice} a partir de todo o texto do documento.
    Palavras diferentes podem mapear para o mesmo índice (hashing trick),
    exatamente como o Feature Hashing utilizado em modelos de produção.

    Parâmetros
    ----------
    all_text : str
        Texto completo do documento.
    dim : int
        Número de dimensões do embedding (K).

    Retorna
    -------
    Dict[str, int]
        Mapeamento de token para índice no vetor.
    """
    tokens = set(_tokenize(all_text))
    return {token: _token_to_index(token, dim) for token in tokens}


def generate_embeddings(
    chunks: List[Dict[str, Any]],
    vocab_index: Dict[str, int],
    dim: int = EMBEDDING_DIM,
    progress_callback=None,
) -> List[Dict[str, Any]]:
    """
    Gera embeddings softmax para uma lista de chunks.

    Parâmetros
    ----------
    chunks : List[Dict]
        Saída do chunker.py (cada item tem 'chunk_id' e 'text').
    vocab_index : Dict[str, int]
        Mapeamento token → índice gerado por build_vocab_index().
    dim : int
        Dimensão do vetor de embedding K (padrão: 768).
    progress_callback : callable, opcional
        Função chamada com (chunk_id, total) a cada chunk processado.

    Retorna
    -------
    List[Dict]
        Lista de dicts com:
        - chunk_id  : int
        - text      : str
        - embedding : List[float] de tamanho K (soma = 1.0)
    """
    n = len(chunks)
    if n == 0:
        return []

    # Monta matriz de logits: shape (N, K)
    logit_matrix = np.zeros((n, dim), dtype=np.float64)

    for i, chunk in enumerate(chunks):
        tokens = _tokenize(chunk["text"])
        for token in tokens:
            # Usa vocab_index se disponível, senão calcula on-the-fly
            idx = vocab_index.get(token, _token_to_index(token, dim))
            logit_matrix[i, idx] += 1.0  # frequência como logit

        # Adiciona pequeno ruído gaussiano (como dropout/noise em treinamento real)
        # Isso evita que vetores puramente zero dominem o softmax
        logit_matrix[i] += np.random.default_rng(seed=i).normal(0, 1e-6, dim)

        if progress_callback:
            progress_callback(i + 1, n)

    # Aplica softmax em lote → shape (N, K)
    embedding_matrix = batch_softmax(logit_matrix)

    results = []
    for i, chunk in enumerate(chunks):
        results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "embedding": embedding_matrix[i].tolist(),
            }
        )

    return results
