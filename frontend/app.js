/* ============================================================
   Reasoning Object Tracking — Frontend Logic
   ============================================================ */

// ---- DOM References ----
const $ = (sel) => document.querySelector(sel);
const form = $("#upload-form");
const videoInput = $("#video-input");
const queryInput = $("#query-input");
const submitBtn = $("#submit-btn");
const dropZone = $("#drop-zone");
const filePreview = $("#file-preview");
const fileNameEl = $("#file-name");
const fileSizeEl = $("#file-size");
const fileRemoveBtn = $("#file-remove");
const uploadView = $("#upload-view");
const trackingView = $("#tracking-view");
const canvas = $("#video-canvas");
const ctx = canvas.getContext("2d");
const statusText = $("#status-text");
const statusBeacon = $("#status-beacon");
const frameCounter = $("#frame-counter");
const fpsValue = $("#fps-value");
const progressFill = $("#progress-fill");
const progressGlow = $("#progress-glow");
const displayQuery = $("#display-query");
const objectList = $("#object-list");
const targetCount = $("#target-count");
const reasoningText = $("#reasoning-text");
const reasoningBadge = $("#reasoning-badge");
const resetBtn = $("#reset-btn");

// ---- State ----
let ws = null;
let totalFrames = 0;
let currentFrame = 0;
let fpsFrames = 0;
let fpsTimer = null;
let lastFpsUpdate = 0;

// ---- Color Palette (matches backend annotator.py) ----
const COLORS = [
    "#00ff80", "#4dabff", "#ff4060", "#ffcc00",
    "#00e5ff", "#e040fb", "#76ff03", "#ff9100",
];

function getColor(i) { return COLORS[i % COLORS.length]; }

function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1048576).toFixed(1) + " MB";
}

// ---- Drag & Drop ----
["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.add("drag-over");
    });
});

["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
    });
});

dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("video/")) {
        // Set the file on the input (via DataTransfer)
        const dt = new DataTransfer();
        dt.items.add(file);
        videoInput.files = dt.files;
        showFilePreview(file);
    }
});

// ---- File Selection ----
videoInput.addEventListener("change", () => {
    const file = videoInput.files[0];
    if (file) showFilePreview(file);
});

function showFilePreview(file) {
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = formatBytes(file.size);
    filePreview.classList.remove("hidden");
    dropZone.style.display = "none";
}

fileRemoveBtn.addEventListener("click", () => {
    videoInput.value = "";
    filePreview.classList.add("hidden");
    dropZone.style.display = "";
});

// ---- Form Submit ----
form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const file = videoInput.files[0];
    const query = queryInput.value.trim();
    if (!file || !query) return;

    // UI: loading state
    submitBtn.disabled = true;
    submitBtn.querySelector(".btn-text").classList.add("hidden");
    submitBtn.querySelector(".btn-arrow").classList.add("hidden");
    submitBtn.querySelector(".btn-loader").classList.remove("hidden");

    try {
        const formData = new FormData();
        formData.append("file", file);
        formData.append("query", query);

        const resp = await fetch("/upload", { method: "POST", body: formData });
        if (!resp.ok) {
            const err = await resp.json();
            throw new Error(err.detail || "Upload failed");
        }

        const { job_id } = await resp.json();

        // Switch views
        displayQuery.textContent = query;
        uploadView.classList.add("hidden");
        trackingView.classList.remove("hidden");
        setStatus("analyzing", "Gemma is reasoning...");

        // Connect WebSocket
        const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
        ws = new WebSocket(`${wsProto}//${location.host}/ws/track/${job_id}`);
        ws.binaryType = "arraybuffer";
        ws.onmessage = handleMessage;
        ws.onerror = () => setStatus("error", "Connection error");
        ws.onclose = () => {
            if (statusBeacon.className.includes("error")) return;
            setStatus("done", "Connection closed");
        };

    } catch (err) {
        showError(err.message);
        resetSubmitBtn();
    }
});

// ---- WebSocket Handler ----
function handleMessage(event) {
    if (typeof event.data === "string") {
        const data = JSON.parse(event.data);

        switch (data.type) {
            case "init":
                handleInit(data);
                break;
            case "frame":
                handleFrameMeta(data);
                break;
            case "done":
                handleDone();
                break;
            case "error":
                setStatus("error", data.message);
                resetBtn.classList.remove("hidden");
                break;
        }
    } else {
        // Binary JPEG frame
        renderFrame(event.data);
    }
}

function handleInit(data) {
    totalFrames = data.frame_count;
    setStatus("tracking", "Tracking");

    // Activate viewport effects
    $(".viewport-frame").classList.add("active");

    // Populate targets
    objectList.innerHTML = "";
    data.targets.forEach((target, i) => {
        const li = document.createElement("li");
        li.style.animationDelay = `${i * 0.08}s`;

        const dot = document.createElement("span");
        dot.className = "object-color-dot";
        dot.style.background = getColor(i);
        dot.style.color = getColor(i);

        const label = document.createElement("span");
        label.textContent = target;

        li.appendChild(dot);
        li.appendChild(label);
        objectList.appendChild(li);
    });

    targetCount.textContent = data.targets.length;

    // Start FPS counter
    lastFpsUpdate = performance.now();
    fpsFrames = 0;
    fpsTimer = setInterval(updateFPS, 1000);
}

function handleFrameMeta(data) {
    currentFrame = data.frame_index + 1;
    frameCounter.textContent = `${currentFrame} / ${totalFrames}`;

    const pct = (currentFrame / totalFrames) * 100;
    progressFill.style.width = pct + "%";
    progressGlow.style.left = `calc(${pct}% - 30px)`;

    if (data.reasoning) {
        reasoningText.classList.add("updating");
        requestAnimationFrame(() => {
            reasoningText.textContent = data.reasoning;
            reasoningText.classList.remove("updating");
            reasoningBadge.classList.remove("hidden");
        });
    }
}

function handleDone() {
    setStatus("done", "Analysis complete");
    $(".viewport-frame").classList.remove("active");
    reasoningBadge.classList.add("hidden");
    resetBtn.classList.remove("hidden");
    if (fpsTimer) clearInterval(fpsTimer);
    fpsValue.textContent = "--";
}

function renderFrame(arrayBuffer) {
    fpsFrames++;
    const blob = new Blob([arrayBuffer], { type: "image/jpeg" });
    createImageBitmap(blob).then((bitmap) => {
        if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
            canvas.width = bitmap.width;
            canvas.height = bitmap.height;
        }
        ctx.drawImage(bitmap, 0, 0);
    });
}

function updateFPS() {
    const now = performance.now();
    const elapsed = (now - lastFpsUpdate) / 1000;
    if (elapsed > 0) {
        const fps = Math.round(fpsFrames / elapsed);
        fpsValue.textContent = fps;
    }
    fpsFrames = 0;
    lastFpsUpdate = now;
}

// ---- Status Management ----
function setStatus(state, text) {
    statusBeacon.className = "status-beacon " + state;
    statusText.textContent = text;
}

function showError(msg) {
    // Simple inline error (no alert)
    const existing = $(".inline-error");
    if (existing) existing.remove();

    const el = document.createElement("div");
    el.className = "inline-error";
    el.style.cssText = `
        margin-top: 12px; padding: 12px 16px;
        background: rgba(255,64,96,0.08);
        border: 1px solid rgba(255,64,96,0.2);
        border-radius: 8px;
        font-size: 0.85rem; color: #ff4060;
    `;
    el.textContent = msg;
    form.appendChild(el);
    setTimeout(() => el.remove(), 6000);
}

function resetSubmitBtn() {
    submitBtn.disabled = false;
    submitBtn.querySelector(".btn-text").classList.remove("hidden");
    submitBtn.querySelector(".btn-arrow").classList.remove("hidden");
    submitBtn.querySelector(".btn-loader").classList.add("hidden");
}

// ---- Reset ----
resetBtn.addEventListener("click", () => {
    if (ws) { ws.close(); ws = null; }
    if (fpsTimer) { clearInterval(fpsTimer); fpsTimer = null; }

    trackingView.classList.add("hidden");
    uploadView.classList.remove("hidden");
    resetBtn.classList.add("hidden");

    // Reset upload form
    resetSubmitBtn();
    videoInput.value = "";
    filePreview.classList.add("hidden");
    dropZone.style.display = "";
    form.reset();

    // Reset tracking state
    objectList.innerHTML = "";
    reasoningText.textContent = "Waiting for analysis...";
    reasoningBadge.classList.add("hidden");
    frameCounter.textContent = "-- / --";
    fpsValue.textContent = "--";
    progressFill.style.width = "0%";
    progressGlow.style.left = "0%";
    targetCount.textContent = "0";
    totalFrames = 0;
    currentFrame = 0;
    fpsFrames = 0;

    $(".viewport-frame").classList.remove("active");

    // Remove any inline errors
    const err = $(".inline-error");
    if (err) err.remove();
});
