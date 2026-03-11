"""
csv_exporter.py
---------------
Exporta os vetores de embedding gerados para um arquivo .csv.

Formato do CSV:
    chunk_id | text | dim_0 | dim_1 | ... | dim_767

Cada linha representa um chunk do documento original.
Os valores dim_* são floats que somam 1.0 (distribuição softmax).
"""

import os
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd


def export_embeddings_to_csv(
    embeddings: List[Dict[str, Any]],
    output_path: str,
    dim: int = 768,
) -> str:
    """
    Salva os embeddings em um arquivo CSV.

    Parâmetros
    ----------
    embeddings : List[Dict]
        Saída de embedding_generator.generate_embeddings().
        Cada dict contém: 'chunk_id', 'text', 'embedding' (lista de floats).
    output_path : str
        Caminho completo do arquivo CSV a ser criado.
    dim : int
        Número de dimensões (K). Padrão: 768.

    Retorna
    -------
    str
        Caminho absoluto do arquivo CSV gerado.
    """
    # Garante que o diretório de saída existe
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Monta os dados para o DataFrame
    rows = []
    for item in embeddings:
        row = {
            "chunk_id": item["chunk_id"],
            "text": item["text"],
        }
        embedding = item["embedding"]
        for i in range(dim):
            row[f"dim_{i}"] = embedding[i] if i < len(embedding) else 0.0
        rows.append(row)

    df = pd.DataFrame(rows)

    # Salva CSV com encoding UTF-8 (suporte a português)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    return os.path.abspath(output_path)
