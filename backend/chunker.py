"""
chunker.py
----------
Quebra um texto em chunks de palavras com overlap configurável.
Suporta textos em português (UTF-8 com acentos e caracteres especiais).
"""

import re
from typing import List, Dict, Any


def tokenize_words(text: str) -> List[str]:
    """
    Divide o texto em palavras, preservando acentos e caracteres especiais do português.
    Remove pontuação solta mas mantém palavras com hífen (ex: "guarda-chuva").
    """
    # Mantém letras (incluindo acentuadas), números e hífens entre palavras
    words = re.findall(r"[A-Za-zÀ-ÿ0-9]+(?:-[A-Za-zÀ-ÿ0-9]+)*", text)
    return [w for w in words if w]


def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 50,
) -> List[Dict[str, Any]]:
    """
    Divide o texto em chunks de `chunk_size` palavras com sobreposição de `overlap` palavras.

    Parâmetros
    ----------
    text : str
        Texto completo extraído do documento.
    chunk_size : int
        Número de palavras por chunk.
    overlap : int
        Número de palavras compartilhadas entre chunks consecutivos.

    Retorna
    -------
    List[Dict]
        Lista de dicionários com:
        - chunk_id     : int  — índice do chunk (começando em 0)
        - text         : str  — texto do chunk
        - start_word   : int  — índice da primeira palavra no texto original
        - end_word     : int  — índice da última palavra (exclusivo) no texto original
        - word_count   : int  — número de palavras no chunk
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap deve ser >= 0 e < chunk_size.")

    words = tokenize_words(text)
    total_words = len(words)

    if total_words == 0:
        return []

    chunks = []
    step = chunk_size - overlap
    chunk_id = 0
    start = 0

    while start < total_words:
        end = min(start + chunk_size, total_words)
        chunk_words = words[start:end]
        chunk_text_str = " ".join(chunk_words)

        chunks.append(
            {
                "chunk_id": chunk_id,
                "text": chunk_text_str,
                "start_word": start,
                "end_word": end,
                "word_count": len(chunk_words),
            }
        )

        chunk_id += 1

        if end == total_words:
            break

        start += step

    return chunks
