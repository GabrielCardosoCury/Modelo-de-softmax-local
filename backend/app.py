"""
app.py
------
Servidor FastAPI — Pipeline de Embedding com Softmax Local

Rotas:
    POST /upload    — Recebe documento .pdf ou .docx
    POST /process   — Executa o pipeline completo
    GET  /status    — Retorna progresso atual
    GET  /download  — Retorna o CSV gerado
    GET  /viz-data  — Retorna embeddings 2D (PCA) para visualização
    GET  /viz       — Página de visualização interativa
    GET  /          — Serve o frontend (index.html)
"""

import os
import sys
import uuid
import shutil
import asyncio
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Adiciona o diretório atual ao path para imports locais
sys.path.insert(0, os.path.dirname(__file__))

from document_parser import parse_document
from chunker import chunk_text
from embedding_generator import build_vocab_index, generate_embeddings, EMBEDDING_DIM
from csv_exporter import export_embeddings_to_csv
from pca_reducer import compute_viz_data

# ─── Configurações ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
FRONTEND_DIR = BASE_DIR / "frontend"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ─── Estado Global da Sessão ──────────────────────────────────────────────────
pipeline_state = {
    "status": "idle",          # idle | uploading | processing | done | error
    "step": "",                # ex: "chunking", "embedding", "exporting"
    "progress": 0,             # 0–100
    "total_chunks": 0,
    "processed_chunks": 0,
    "error": None,
    "csv_path": None,
    "doc_name": None,
    "stats": {},
}

# Armazena os dados de visualização após o pipeline
viz_cache: list = []

# Arquivo temporário atual
current_file_path: Optional[str] = None

# ─── App FastAPI ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Softmax Embedding Pipeline",
    description="Pipeline local de embedding usando Softmax, sem APIs externas.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve o frontend estático em /static (assets: styles.css, app.js)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ─── Modelos Pydantic ─────────────────────────────────────────────────────────
class ProcessParams(BaseModel):
    chunk_size: int = 200
    overlap: int = 50
    vocab_dim: int = EMBEDDING_DIM  # K = 768


# ─── Funções Auxiliares ────────────────────────────────────────────────────────
def reset_state():
    """Reseta o estado global do pipeline."""
    global current_file_path, viz_cache
    pipeline_state.update(
        {
            "status": "idle",
            "step": "",
            "progress": 0,
            "total_chunks": 0,
            "processed_chunks": 0,
            "error": None,
            "csv_path": None,
            "doc_name": None,
            "stats": {},
        }
    )
    viz_cache = []
    current_file_path = None


def run_pipeline(file_path: str, params: ProcessParams):
    """
    Executa o pipeline completo em background:
    1. Parse do documento
    2. Chunking com overlap
    3. Geração de embeddings via softmax
    4. Exportação para CSV
    """
    global current_file_path

    try:
        dim = params.vocab_dim

        # ── Etapa 1: Parse ────────────────────────────────────────────────────
        pipeline_state["step"] = "parsing"
        pipeline_state["progress"] = 5
        text = parse_document(file_path)

        if not text.strip():
            raise ValueError("O documento não contém texto legível.")

        pipeline_state["progress"] = 15

        # ── Etapa 2: Vocabulário ──────────────────────────────────────────────
        pipeline_state["step"] = "building_vocab"
        pipeline_state["progress"] = 20
        vocab_index = build_vocab_index(text, dim=dim)

        # ── Etapa 3: Chunking ────────────────────────────────────────────────
        pipeline_state["step"] = "chunking"
        pipeline_state["progress"] = 25
        chunks = chunk_text(text, chunk_size=params.chunk_size, overlap=params.overlap)

        if not chunks:
            raise ValueError("Não foi possível gerar chunks do documento.")

        total = len(chunks)
        pipeline_state["total_chunks"] = total
        pipeline_state["progress"] = 35

        # ── Etapa 4: Embeddings via Softmax ───────────────────────────────────
        pipeline_state["step"] = "embedding"

        def progress_callback(done: int, total_chunks: int):
            pipeline_state["processed_chunks"] = done
            # Progresso de 35% a 85%
            pipeline_state["progress"] = 35 + int((done / total_chunks) * 50)

        embeddings = generate_embeddings(
            chunks,
            vocab_index,
            dim=dim,
            progress_callback=progress_callback,
        )

        # ── Etapa 5: Redução PCA para visualização ────────────────────────────
        pipeline_state["step"] = "reducing"
        pipeline_state["progress"] = 85

        global viz_cache
        viz_cache = compute_viz_data(embeddings)

        # ── Etapa 6: Exportar CSV ─────────────────────────────────────────────
        pipeline_state["step"] = "exporting"
        pipeline_state["progress"] = 90

        csv_filename = f"embeddings_{uuid.uuid4().hex[:8]}.csv"
        csv_path = str(OUTPUT_DIR / csv_filename)
        export_embeddings_to_csv(embeddings, csv_path, dim=dim)

        # ── Finalizado ────────────────────────────────────────────────────────
        pipeline_state["csv_path"] = csv_path
        pipeline_state["stats"] = {
            "total_words": sum(c["word_count"] for c in chunks),
            "total_chunks": total,
            "embedding_dim": dim,
            "chunk_size": params.chunk_size,
            "overlap": params.overlap,
            "vocab_tokens": len(vocab_index),
            "doc_name": pipeline_state.get("doc_name", ""),
        }
        pipeline_state["step"] = "done"
        pipeline_state["progress"] = 100
        pipeline_state["status"] = "done"

    except Exception as e:
        pipeline_state["status"] = "error"
        pipeline_state["error"] = str(e)
        pipeline_state["step"] = "error"
    finally:
        # Remove arquivo temporário de upload
        if file_path and os.path.exists(file_path):
            os.remove(file_path)


# ─── Rotas ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=FileResponse)
async def serve_frontend():
    """Serve o frontend HTML."""
    index = FRONTEND_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Frontend não encontrado.")
    return FileResponse(str(index))


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Recebe um arquivo .pdf ou .docx.
    Retorna confirmação com nome e tamanho do arquivo.
    """
    global current_file_path

    # Valida extensão
    ext = Path(file.filename).suffix.lower()
    if ext not in {".pdf", ".docx"}:
        raise HTTPException(
            status_code=400,
            detail=f"Formato '{ext}' não suportado. Envie um arquivo .pdf ou .docx."
        )

    # Reseta estado e salva arquivo
    reset_state()
    pipeline_state["status"] = "uploading"
    pipeline_state["doc_name"] = file.filename

    unique_name = f"{uuid.uuid4().hex}{ext}"
    save_path = str(UPLOAD_DIR / unique_name)

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    current_file_path = save_path
    size_kb = os.path.getsize(save_path) / 1024

    pipeline_state["status"] = "uploaded"

    return JSONResponse(
        {
            "message": "Arquivo recebido com sucesso.",
            "filename": file.filename,
            "size_kb": round(size_kb, 2),
            "ext": ext,
        }
    )


@app.post("/process")
async def process_document(params: ProcessParams, background_tasks: BackgroundTasks):
    """
    Inicia o pipeline de processamento em background:
    parse → chunk → softmax embed → CSV export.
    """
    global current_file_path

    if not current_file_path or not os.path.exists(current_file_path):
        raise HTTPException(status_code=400, detail="Nenhum arquivo carregado. Faça o upload primeiro.")

    if pipeline_state["status"] == "processing":
        raise HTTPException(status_code=409, detail="Processamento já em andamento.")

    # Valida parâmetros
    if params.chunk_size < 10:
        raise HTTPException(status_code=400, detail="chunk_size deve ser >= 10 palavras.")
    if params.overlap < 0 or params.overlap >= params.chunk_size:
        raise HTTPException(status_code=400, detail="overlap deve ser >= 0 e < chunk_size.")
    if params.vocab_dim not in {256, 512, 768, 1024}:
        raise HTTPException(status_code=400, detail="vocab_dim deve ser 256, 512, 768 ou 1024.")

    pipeline_state["status"] = "processing"
    pipeline_state["progress"] = 0

    file_to_process = current_file_path
    background_tasks.add_task(run_pipeline, file_to_process, params)

    return JSONResponse({"message": "Pipeline iniciado.", "params": params.dict()})


@app.get("/status")
async def get_status():
    """Retorna o estado atual do pipeline (para polling do frontend)."""
    return JSONResponse(pipeline_state)


@app.get("/download")
async def download_csv():
    """Retorna o CSV de embeddings gerado."""
    csv_path = pipeline_state.get("csv_path")

    if not csv_path or not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="CSV não encontrado. Execute o pipeline primeiro.")

    return FileResponse(
        path=csv_path,
        filename="embeddings.csv",
        media_type="text/csv",
    )


@app.get("/viz-data")
async def get_viz_data():
    """
    Retorna os embeddings reduzidos a 2D via PCA para visualização interativa.
    Cada item contém: chunk_id, text, x (PC1), y (PC2), word_count, text_preview.
    """
    if not viz_cache:
        raise HTTPException(
            status_code=404,
            detail="Dados de visualização não disponíveis. Execute o pipeline primeiro."
        )
    return JSONResponse({"points": viz_cache, "total": len(viz_cache)})


@app.get("/viz", response_class=FileResponse)
async def serve_viz():
    """Serve a página de visualização interativa de embeddings."""
    viz_page = FRONTEND_DIR / "viz.html"
    if not viz_page.exists():
        raise HTTPException(status_code=404, detail="Página de visualização não encontrada.")
    return FileResponse(str(viz_page))


@app.post("/reset")
async def reset():
    """Reseta o estado do pipeline para nova sessão."""
    reset_state()
    return JSONResponse({"message": "Estado resetado."})


# ─── Entrypoint ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
