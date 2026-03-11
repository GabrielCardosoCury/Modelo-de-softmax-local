# Pipeline — Softmax Embedding Local

## Fluxo Completo

```mermaid
flowchart TD
    USER(["👤 Usuário"]) -->|"POST /upload\n(.pdf ou .docx)"| UPLOAD

    subgraph API ["🖥️ app.py — FastAPI"]
        UPLOAD["📥 Upload\n& Validação"]
        PROCESS["POST /process\n(chunk_size, overlap, dim)"]
        STATUS["GET /status\n(polling de progresso)"]
        DOWNLOAD["GET /download\n(CSV)"]
        VIZ["GET /viz-data\n(JSON 2D)"]
    end

    UPLOAD --> PROCESS
    PROCESS -->|"BackgroundTask"| PIPELINE

    subgraph PIPELINE ["⚙️ run_pipeline() — Background"]
        direction TB

        P1["📄 1. PARSE\ndocument_parser.py\n→ texto bruto (str)"]
        P2["🔤 2. VOCABULÁRIO\nbuild_vocab_index()\nhash(token) % 768\n→ Dict token→índice"]
        P3["✂️ 3. CHUNKING\nchunker.py\njanela deslizante\n(chunk_size=200, overlap=50)\n→ List de chunks"]
        P4["🧮 4. LOGITS\npara cada token no chunk:\nlogit_matrix[i, idx] += 1.0\n+ ruído gaussiano 1e-6\n→ matriz (N × 768)"]
        P5["📊 5. SOFTMAX\nsoftmax_engine.py\nz_i = e^x_i / Σe^x_j\n(estabilidade: subtrai max)\n→ matriz (N × 768)\nΣ de cada linha = 1.0"]
        P6["📉 6. PCA 2D\npca_reducer.py\nSVD sobre matriz centrada\n→ projeção nos 2\ncomponentes principais\n→ coordenadas (x, y)"]
        P7["💾 7. CSV EXPORT\ncsv_exporter.py\nchunk_id, text,\ndim_0…dim_767\n→ embeddings.csv"]

        P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7
    end

    PIPELINE -->|"viz_cache = [...]\n(List de dicts x,y)"| VIZ
    PIPELINE -->|"csv_path"| DOWNLOAD
    PIPELINE -->|"progress 0→100%"| STATUS

    STATUS -->|"polling"| USER
    DOWNLOAD -->|"embeddings.csv"| USER
    VIZ -->|"JSON com x, y\npor chunk"| VIZHTML["📈 viz.html\n(Plotly 2D)"]
    VIZHTML --> USER
```

---

## O que acontece dentro do Softmax

```mermaid
flowchart LR
    TXT["Texto do chunk\n'Java é uma linguagem...'"]
    TOK["Tokens normalizados\n['java','e','uma','linguagem',...]"]
    LOGIT["Vetor de Logits\n768 posições, quase tudo 0\nposição hash('java') = 3\nposição hash('linguagem') = 1\n+ ruído ~1e-6 em todas"]
    SOFT["Softmax\ne^x_i / Σe^x_j"]
    EMBD["Embedding\n768 probabilidades\n(0 < valor < 1)\nΣ = 1.0"]

    TXT -->|"_tokenize()"| TOK
    TOK -->|"hash(token) % 768\n→ índice"| LOGIT
    LOGIT --> SOFT --> EMBD
```

---

## Redução PCA para Visualização

```mermaid
flowchart LR
    M768["Matriz de Embeddings\n(N chunks × 768 dims)"]
    CTR["Centra os dados\nX - mean(X, axis=0)"]
    SVD["SVD\nU, S, Vt = svd(X_central)"]
    PROJ["Projeta nos 2\ncomponentes principais\nX @ Vt[:2].T"]
    NORM["Normaliza para\n-1 a 1 por eixo"]
    PLOT["Scatter 2D\n(PC1 × PC2)\nchunks similares\nficam agrupados"]

    M768 --> CTR --> SVD --> PROJ --> NORM --> PLOT
```

---

## Busca por Similaridade (RAG)

```mermaid
flowchart TD
    Q["❓ Query do usuário"]
    QE["Embedding da query\n(mesmo pipeline softmax)"]
    COS["Similaridade de Cosseno\ncos θ = A·B / |A||B|"]
    RANK["Ranking dos chunks\n(score mais próximo de 1.0)"]
    RESP["Chunk mais relevante\nretornado como contexto"]

    Q --> QE --> COS
    EMBD_DOC["📚 Embeddings dos chunks\n(já calculados)"] --> COS
    COS --> RANK --> RESP
```

> **Nota:** Como o softmax gera valores sempre ≥ 0, o score de cosseno entre dois chunks ficará entre **0 e 1** (nunca negativo), pois o produto escalar de dois vetores positivos é sempre positivo.
