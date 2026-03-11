"""
document_parser.py
------------------
Extrai texto puro de arquivos .pdf e .docx.
Suporta textos em português com acentos e caracteres UTF-8.
"""

import os
from pathlib import Path


def parse_document(file_path: str) -> str:
    """
    Extrai texto de um arquivo .pdf ou .docx.

    Parâmetros
    ----------
    file_path : str
        Caminho absoluto para o arquivo a ser processado.

    Retorna
    -------
    str
        Texto extraído como string única (parágrafos separados por newline).

    Raises
    ------
    ValueError
        Se a extensão do arquivo não for suportada.
    FileNotFoundError
        Se o arquivo não existir.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")

    ext = path.suffix.lower()

    if ext == ".pdf":
        return _parse_pdf(str(path))
    elif ext == ".docx":
        return _parse_docx(str(path))
    else:
        raise ValueError(
            f"Formato '{ext}' não suportado. Use .pdf ou .docx."
        )


def _parse_pdf(file_path: str) -> str:
    """Extrai texto de um PDF usando PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF não instalado. Execute: pip install pymupdf")

    doc = fitz.open(file_path)
    pages_text = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            pages_text.append(text.strip())

    doc.close()
    return "\n".join(pages_text)


def _parse_docx(file_path: str) -> str:
    """Extrai texto de um arquivo .docx usando python-docx."""
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx não instalado. Execute: pip install python-docx")

    doc = Document(file_path)
    paragraphs = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    # Também extrai tabelas
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                paragraphs.append(row_text)

    return "\n".join(paragraphs)
