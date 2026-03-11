/**
 * app.js — Softmax Embedding Pipeline Frontend
 * Gerencia: upload drag-and-drop, parâmetros, polling de status, preview e download.
 */

const API = 'http://localhost:8000';

// ── Estado ────────────────────────────────────────────────────────────────────
let uploadedFile = null;
let pollingTimer = null;
let embeddingData = [];

// ── DOM Refs ──────────────────────────────────────────────────────────────────
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const uploadError = document.getElementById('uploadError');
const uploadErrorMsg = document.getElementById('uploadErrorMsg');

const chunkSizeEl = document.getElementById('chunkSize');
const chunkSizeVal = document.getElementById('chunkSizeVal');
const overlapEl = document.getElementById('overlap');
const overlapVal = document.getElementById('overlapVal');
const vocabDimEl = document.getElementById('vocabDim');
const processBtn = document.getElementById('processBtn');
const processBtnIcon = document.getElementById('processBtnIcon');
const processBtnText = document.getElementById('processBtnText');

const processingSection = document.getElementById('processingSection');
const statusLabel = document.getElementById('statusLabel');
const progressFill = document.getElementById('progressFill');
const progressPct = document.getElementById('progressPct');
const progressLabel = document.getElementById('progressLabel');
const progressBar = document.querySelector('.progress-bar');
const processingError = document.getElementById('processingError');
const processingErrorMsg = document.getElementById('processingErrorMsg');

const resultsSection = document.getElementById('resultsSection');
const previewBody = document.getElementById('previewBody');
const downloadBtn = document.getElementById('downloadBtn');
const resetBtn = document.getElementById('resetBtn');

// Stats
const statChunks = document.getElementById('statChunks');
const statWords = document.getElementById('statWords');
const statDim = document.getElementById('statDim');
const statOverlap = document.getElementById('statOverlap');
const statVocab = document.getElementById('statVocab');
const statChunkSize = document.getElementById('statChunkSize');

// Pipeline step elements
const STEPS = {
    parsing: document.getElementById('step-parsing'),
    building_vocab: document.getElementById('step-chunking'), // maps to same visual
    chunking: document.getElementById('step-chunking'),
    embedding: document.getElementById('step-embedding'),
    reducing: document.getElementById('step-embedding'), // PCA happens after embedding
    exporting: document.getElementById('step-exporting'),
    done: document.getElementById('step-exporting'),
};

// ── Range Sliders ─────────────────────────────────────────────────────────────
chunkSizeEl.addEventListener('input', () => {
    const v = parseInt(chunkSizeEl.value);
    chunkSizeVal.textContent = `${v} palavras`;
    // Ensure overlap < chunk_size
    const maxOv = Math.min(150, v - 10);
    if (parseInt(overlapEl.value) >= v) {
        overlapEl.value = Math.max(0, v - 10);
        overlapVal.textContent = `${overlapEl.value} palavras`;
    }
    overlapEl.max = maxOv;
});

overlapEl.addEventListener('input', () => {
    overlapVal.textContent = `${overlapEl.value} palavras`;
});

// ── Drag & Drop ───────────────────────────────────────────────────────────────
dropZone.addEventListener('click', (e) => {
    if (e.target !== fileInput) fileInput.click();
});

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
});

fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

// ── Handle File Selection ─────────────────────────────────────────────────────
async function handleFile(file) {
    hideError(uploadError);
    const ext = file.name.split('.').pop().toLowerCase();

    if (!['pdf', 'docx'].includes(ext)) {
        showError(uploadError, uploadErrorMsg, `Formato .${ext} não suportado. Use .pdf ou .docx.`);
        return;
    }

    // UI optimistic feedback
    uploadedFile = file;
    setFileInfo(file.name, file.size);
    processBtn.disabled = true;
    processBtnText.textContent = 'Enviando...';

    try {
        const formData = new FormData();
        formData.append('file', file);

        const res = await fetch(`${API}/upload`, { method: 'POST', body: formData });
        const data = await res.json();

        if (!res.ok) throw new Error(data.detail || 'Erro no upload.');

        // Sucesso
        setFileInfo(data.filename, null, data.size_kb);
        processBtn.disabled = false;
        processBtnText.textContent = 'Processar Pipeline';

    } catch (err) {
        showError(uploadError, uploadErrorMsg, err.message);
        uploadedFile = null;
        clearFileInfo();
        processBtn.disabled = true;
    }
}

// ── Process Button ────────────────────────────────────────────────────────────
processBtn.addEventListener('click', startPipeline);

async function startPipeline() {
    if (!uploadedFile) return;

    // Disable controls
    processBtn.disabled = true;
    processBtnIcon.textContent = '';
    processBtnText.innerHTML = '<span class="spinner"></span> Processando...';

    // Show processing section
    showSection(processingSection);
    hideSection(resultsSection);
    hideError(processingError);
    resetSteps();
    setProgress(0, 'Iniciando pipeline...');

    const params = {
        chunk_size: parseInt(chunkSizeEl.value),
        overlap: parseInt(overlapEl.value),
        vocab_dim: parseInt(vocabDimEl.value),
    };

    try {
        const res = await fetch(`${API}/process`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(params),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Erro ao iniciar pipeline.');

        // Start polling
        startPolling();

    } catch (err) {
        showError(processingError, processingErrorMsg, err.message);
        resetProcessBtn();
    }
}

// ── Polling ───────────────────────────────────────────────────────────────────
function startPolling() {
    clearInterval(pollingTimer);
    pollingTimer = setInterval(pollStatus, 600);
}

function stopPolling() {
    clearInterval(pollingTimer);
    pollingTimer = null;
}

async function pollStatus() {
    try {
        const res = await fetch(`${API}/status`);
        const data = await res.json();

        updateStepUI(data.step);
        setProgress(data.progress, stepLabel(data.step));

        if (data.processed_chunks && data.total_chunks) {
            statusLabel.textContent =
                `Softmax: ${data.processed_chunks} / ${data.total_chunks} chunks`;
        } else {
            statusLabel.textContent = stepLabel(data.step);
        }

        if (data.status === 'done') {
            stopPolling();
            setProgress(100, 'Concluído!');
            await onPipelineDone(data.stats);
        }

        if (data.status === 'error') {
            stopPolling();
            showError(processingError, processingErrorMsg, data.error || 'Erro desconhecido.');
            resetProcessBtn();
        }

    } catch (err) {
        // Network hiccup — keep polling
        console.warn('Polling error:', err.message);
    }
}

// ── Pipeline Done ─────────────────────────────────────────────────────────────
async function onPipelineDone(stats) {
    // Fetch a preview of the CSV data
    try {
        const res = await fetch(`${API}/status`);
        const data = await res.json();

        // Update stats
        if (stats) {
            statChunks.textContent = fmt(stats.total_chunks);
            statWords.textContent = fmt(stats.total_words);
            statDim.textContent = stats.embedding_dim;
            statOverlap.textContent = stats.overlap;
            statVocab.textContent = fmt(stats.vocab_tokens);
            statChunkSize.textContent = stats.chunk_size;
        }
    } catch (_) { }

    // Fetch the CSV to build preview table
    try {
        const res = await fetch(`${API}/download`);
        const text = await res.text();
        renderPreviewTable(text);
    } catch (_) { }

    showSection(resultsSection);
    resetProcessBtn();
}

// ── Preview Table ─────────────────────────────────────────────────────────────
function renderPreviewTable(csvText) {
    const lines = csvText.trim().split('\n');
    if (lines.length < 2) return;

    previewBody.innerHTML = '';

    // Show first 8 data rows
    const dataLines = lines.slice(1, 9);
    dataLines.forEach((line) => {
        const cols = csvLine(line);
        const id = cols[0] || '';
        const text = cols[1] || '';
        // dims start at index 2
        const d0 = parseFloat(cols[2] || 0).toExponential(3);
        const d1 = parseFloat(cols[3] || 0).toExponential(3);
        const d2 = parseFloat(cols[4] || 0).toExponential(3);
        const d3 = parseFloat(cols[5] || 0).toExponential(3);
        const d4 = parseFloat(cols[6] || 0).toExponential(3);

        const tr = document.createElement('tr');
        tr.innerHTML = `
      <td class="mono">${escHtml(id)}</td>
      <td class="text-cell" title="${escHtml(text)}">${escHtml(text.slice(0, 80))}${text.length > 80 ? '…' : ''}</td>
      <td class="mono">${d0}</td>
      <td class="mono">${d1}</td>
      <td class="mono">${d2}</td>
      <td class="mono">${d3}</td>
      <td class="mono">${d4}</td>
      <td class="mono" style="color:#475569;">···</td>
    `;
        previewBody.appendChild(tr);
    });
}

/** Parses a single CSV line, handling quoted fields. */
function csvLine(line) {
    const result = [];
    let cur = '', inQuote = false;
    for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (ch === '"') { inQuote = !inQuote; }
        else if (ch === ',' && !inQuote) { result.push(cur); cur = ''; }
        else { cur += ch; }
    }
    result.push(cur);
    return result;
}

// ── Download ──────────────────────────────────────────────────────────────────
downloadBtn.addEventListener('click', () => {
    const a = document.createElement('a');
    a.href = `${API}/download`;
    a.download = 'embeddings.csv';
    a.click();
});

// ── Reset ─────────────────────────────────────────────────────────────────────
resetBtn.addEventListener('click', async () => {
    try { await fetch(`${API}/reset`, { method: 'POST' }); } catch (_) { }
    uploadedFile = null;
    clearFileInfo();
    hideSection(processingSection);
    hideSection(resultsSection);
    hideError(uploadError);
    hideError(processingError);
    resetSteps();
    setProgress(0, 'Aguardando...');
    previewBody.innerHTML = '';
    processBtn.disabled = true;
    resetProcessBtn();
    fileInput.value = '';
});

// ── UI Helpers ────────────────────────────────────────────────────────────────
function showSection(el) { el.classList.add('visible'); }
function hideSection(el) { el.classList.remove('visible'); }

function showError(container, msgEl, msg) {
    msgEl.textContent = msg;
    container.style.display = 'flex';
}

function hideError(container) { container.style.display = 'none'; }

function setProgress(pct, label) {
    pct = Math.min(100, Math.max(0, pct));
    progressFill.style.width = `${pct}%`;
    progressPct.textContent = `${pct}%`;
    progressLabel.textContent = label || '';
    progressBar.setAttribute('aria-valuenow', pct);
}

function setFileInfo(name, sizeBytes, sizeKb) {
    fileInfo.classList.add('visible');
    dropZone.classList.add('has-file');
    fileName.textContent = name;
    if (sizeKb != null) {
        fileSize.textContent = `${sizeKb.toFixed(1)} KB`;
    } else if (sizeBytes != null) {
        fileSize.textContent = `${(sizeBytes / 1024).toFixed(1)} KB`;
    }
}

function clearFileInfo() {
    fileInfo.classList.remove('visible');
    dropZone.classList.remove('has-file');
    fileName.textContent = '—';
    fileSize.textContent = '—';
}

function resetProcessBtn() {
    processBtnIcon.textContent = '🚀';
    processBtnText.textContent = 'Processar Pipeline';
    processBtn.disabled = !uploadedFile;
}

function resetSteps() {
    Object.values(STEPS).forEach((el) => {
        if (el) el.classList.remove('active', 'done');
    });
}

const STEP_ORDER = ['parsing', 'building_vocab', 'chunking', 'embedding', 'reducing', 'exporting', 'done'];

function updateStepUI(currentStep) {
    const idx = STEP_ORDER.indexOf(currentStep);
    STEP_ORDER.forEach((step, i) => {
        const el = STEPS[step];
        if (!el) return;
        el.classList.remove('active', 'done');
        if (i < idx) el.classList.add('done');
        if (i === idx) el.classList.add('active');
    });
}

const STEP_LABELS = {
    parsing: '📖 Extraindo texto do documento...',
    building_vocab: '🔤 Construindo vocabulário...',
    chunking: '✂️  Quebrando em chunks com overlap...',
    embedding: '🧠 Aplicando Softmax e gerando embeddings...',
    reducing: '📐 Reduzindo dimensões via PCA (768→2D)...',
    exporting: '💾 Exportando CSV...',
    done: '✅ Concluído!',
    error: '❌ Erro no pipeline.',
    '': '⏳ Aguardando...',
};

function stepLabel(step) { return STEP_LABELS[step] || step; }
function fmt(n) { return Number(n).toLocaleString('pt-BR'); }
function escHtml(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
