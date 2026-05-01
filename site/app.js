(function () {
  let data = window.KAN_ARTIFACTS || { stages: [] };
  const examples = window.KAN_EXAMPLES?.examples || [];
  const els = {
    exampleSelect: document.getElementById("exampleSelect"),
    functionInput: document.getElementById("functionInput"),
    functionPreviewCanvas: document.getElementById("functionPreviewCanvas"),
    functionPreviewCurveCanvas: document.getElementById("functionPreviewCurveCanvas"),
    trainButton: document.getElementById("trainButton"),
    functionStatus: document.getElementById("functionStatus"),
    stageSelect: document.getElementById("stageSelect"),
    stageSlider: document.getElementById("stageSlider"),
    playButton: document.getElementById("playButton"),
    statusPill: document.getElementById("statusPill"),
    gridMetric: document.getElementById("gridMetric"),
    widthMetric: document.getElementById("widthMetric"),
    rmseMetric: document.getElementById("rmseMetric"),
    maxResidualMetric: document.getElementById("maxResidualMetric"),
    predictionCaption: document.getElementById("predictionCaption"),
    truthCanvas: document.getElementById("truthCanvas"),
    truthCurveCanvas: document.getElementById("truthCurveCanvas"),
    predCanvas: document.getElementById("predCanvas"),
    predCurveCanvas: document.getElementById("predCurveCanvas"),
    residualCanvas: document.getElementById("residualCanvas"),
    residualCurveCanvas: document.getElementById("residualCurveCanvas"),
    lossCanvas: document.getElementById("lossCanvas"),
    graphImage: document.getElementById("graphImage"),
    formulaBox: document.getElementById("formulaBox")
  };

  let current = 0;
  let timer = null;
  let pollTimer = null;
  let renderToken = 0;
  let activeOverlays = [];
  const expressionNames = new Set(["x", "y", "pi", "e", "sin", "cos", "tan", "tanh", "exp", "log", "sqrt", "abs"]);
  const expressionFns = { sin: Math.sin, cos: Math.cos, tan: Math.tan, tanh: Math.tanh, exp: Math.exp, log: Math.log, sqrt: Math.sqrt, abs: Math.abs };

  function fmt(value, digits = 3) {
    if (value === null || value === undefined || Number.isNaN(value)) return "-";
    if (Math.abs(value) < 0.001 && value !== 0) return value.toExponential(2);
    return Number(value).toFixed(digits);
  }

  function flatten(z) {
    return z.flat().filter((value) => Number.isFinite(value));
  }

  function extent(z, symmetric = false) {
    const values = flatten(z);
    if (!values.length) return [0, 1];
    let min = Math.min(...values);
    let max = Math.max(...values);
    if (symmetric) {
      const bound = Math.max(Math.abs(min), Math.abs(max), 1e-9);
      min = -bound;
      max = bound;
    }
    if (min === max) max = min + 1;
    return [min, max];
  }

  function ramp(t, diverging) {
    const x = Math.max(0, Math.min(1, t));
    if (diverging) {
      if (x < 0.5) {
        const u = x * 2;
        return [
          Math.round(36 + 190 * u),
          Math.round(95 + 130 * u),
          Math.round(143 + 90 * u)
        ];
      }
      const u = (x - 0.5) * 2;
      return [
        Math.round(236 - 66 * u),
        Math.round(225 - 188 * u),
        Math.round(233 - 180 * u)
      ];
    }
    return [
      Math.round(23 + 230 * x),
      Math.round(45 + 130 * Math.sin(x * Math.PI)),
      Math.round(74 + 40 * (1 - x))
    ];
  }

  function drawHeatmap(canvas, z, options = {}) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || canvas.width;
    const height = width * 0.76;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const rows = z?.length || 0;
    const cols = z?.[0]?.length || 0;
    if (!rows || !cols) {
      ctx.fillStyle = "#667085";
      ctx.font = "16px system-ui";
      ctx.fillText("No artifact data yet", 20, 34);
      return;
    }
    const [min, max] = extent(z, options.symmetric);
    const cellW = width / cols;
    const cellH = (height - 34) / rows;
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        const t = (z[r][c] - min) / (max - min);
        const [rr, gg, bb] = ramp(t, options.diverging);
        ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
        ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
    ctx.fillStyle = "#15171a";
    ctx.font = "12px system-ui";
    ctx.fillText(`${fmt(min, 3)}`, 0, height - 12);
    const label = `${fmt(max, 3)}`;
    ctx.fillText(label, width - ctx.measureText(label).width, height - 12);
    ctx.strokeStyle = "#d9dde5";
    ctx.strokeRect(0.5, 0.5, width - 1, height - 35);
  }

  function drawSurface(canvas, z, options = {}) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || canvas.width;
    const height = width * 0.68;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const rows = z?.length || 0;
    const cols = z?.[0]?.length || 0;
    if (!rows || !cols) {
      ctx.fillStyle = "#667085";
      ctx.font = "16px system-ui";
      ctx.fillText("No curve data yet", 20, 34);
      return;
    }

    const [min, max] = extent(z, options.symmetric);
    const span = max - min || 1;
    const scale = Math.min(width, height) * 0.34;
    const zScale = height * 0.28;
    const cx = width * 0.5;
    const cy = height * 0.56;
    const sample = Math.max(1, Math.floor(Math.max(rows, cols) / 22));

    function point(row, col) {
      const x = (col / (cols - 1) - 0.5) * 2;
      const y = (row / (rows - 1) - 0.5) * 2;
      const normalizedZ = (z[row][col] - min) / span;
      return {
        x: cx + (x - y) * scale * 0.86,
        y: cy + (x + y) * scale * 0.36 - normalizedZ * zScale,
        t: normalizedZ
      };
    }

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = "#d9dde5";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, width - 1, height - 1);

    function strokeLine(points, alpha) {
      ctx.beginPath();
      points.forEach((p, index) => {
        if (index === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      const last = points[points.length - 1];
      const [rr, gg, bb] = ramp(last.t, options.diverging);
      ctx.strokeStyle = `rgb(${rr},${gg},${bb})`;
      ctx.globalAlpha = alpha;
      ctx.lineWidth = 1.35;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    for (let row = 0; row < rows; row += sample) {
      const points = [];
      for (let col = 0; col < cols; col += sample) points.push(point(row, col));
      strokeLine(points, 0.82);
    }
    for (let col = 0; col < cols; col += sample) {
      const points = [];
      for (let row = 0; row < rows; row += sample) points.push(point(row, col));
      strokeLine(points, 0.52);
    }

    ctx.fillStyle = "#15171a";
    ctx.font = "12px system-ui";
    ctx.fillText(`surface min ${fmt(min, 3)}`, 10, height - 12);
    const label = `max ${fmt(max, 3)}`;
    ctx.fillText(label, width - ctx.measureText(label).width - 10, height - 12);
  }

  function drawPreviewMessage(message) {
    [els.functionPreviewCanvas, els.functionPreviewCurveCanvas].forEach((canvas) => {
      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const width = canvas.clientWidth || canvas.width;
      const height = width * 0.68;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#667085";
      ctx.font = "13px system-ui";
      ctx.fillText(message, 14, 28);
    });
  }

  function compileExpression(expression) {
    const normalized = expression.trim().replaceAll("^", "**");
    if (!normalized) throw new Error("Enter f(x, y)");
    const names = normalized.match(/[A-Za-z_][A-Za-z0-9_]*/g) || [];
    const unknown = names.find((name) => !expressionNames.has(name));
    if (unknown) throw new Error(`Unsupported: ${unknown}`);
    if (/[^-+*/().,\d\sA-Za-z_]/.test(normalized)) throw new Error("Unsupported character");
    return new Function(
      "x",
      "y",
      "pi",
      "e",
      "sin",
      "cos",
      "tan",
      "tanh",
      "exp",
      "log",
      "sqrt",
      "abs",
      `"use strict"; return (${normalized});`
    );
  }

  function previewGrid(expression, n = 45) {
    const fn = compileExpression(expression);
    const rows = [];
    for (let r = 0; r < n; r += 1) {
      const y = -1 + (2 * r) / (n - 1);
      const row = [];
      for (let c = 0; c < n; c += 1) {
        const x = -1 + (2 * c) / (n - 1);
        const value = fn(x, y, Math.PI, Math.E, expressionFns.sin, expressionFns.cos, expressionFns.tan, expressionFns.tanh, expressionFns.exp, expressionFns.log, expressionFns.sqrt, expressionFns.abs);
        if (!Number.isFinite(value)) throw new Error("Non-finite value");
        row.push(value);
      }
      rows.push(row);
    }
    return rows;
  }

  function updateFunctionPreview() {
    try {
      const z = previewGrid(els.functionInput.value);
      drawHeatmap(els.functionPreviewCanvas, z);
      drawSurface(els.functionPreviewCurveCanvas, z);
    } catch (error) {
      drawPreviewMessage(error.message || "Invalid expression");
    }
  }

  function drawLoss(canvas, trainLoss, testLoss) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || canvas.width;
    const height = width * 0.64;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    if (!trainLoss?.length) {
      ctx.fillStyle = "#667085";
      ctx.font = "16px system-ui";
      ctx.fillText("No loss artifact yet", 20, 34);
      return;
    }

    const pad = { left: 54, right: 18, top: 20, bottom: 38 };
    const all = trainLoss.concat(testLoss || []).filter((v) => v > 0);
    const min = Math.log10(Math.min(...all));
    const max = Math.log10(Math.max(...all));
    const span = max - min || 1;
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    function xy(value, index, count) {
      const x = pad.left + (count <= 1 ? 0 : (index / (count - 1)) * plotW);
      const y = pad.top + (1 - (Math.log10(Math.max(value, 1e-12)) - min) / span) * plotH;
      return [x, y];
    }

    function line(values, color) {
      ctx.beginPath();
      values.forEach((value, index) => {
        const [x, y] = xy(value, index, values.length);
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }

    ctx.strokeStyle = "#d9dde5";
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);
    ctx.fillStyle = "#667085";
    ctx.font = "12px system-ui";
    ctx.fillText("log RMSE", 8, pad.top + 12);
    ctx.fillText("step", width - 48, height - 12);
    line(trainLoss, "#205f8f");
    if (testLoss?.length) line(testLoss, "#aa2026");
    ctx.fillStyle = "#205f8f";
    ctx.fillText("train", pad.left + 8, pad.top + 18);
    ctx.fillStyle = "#aa2026";
    ctx.fillText("test", pad.left + 60, pad.top + 18);
  }

  function setStageControls(index) {
    const stages = data.stages || [];
    current = Math.max(0, Math.min(index, stages.length - 1));
    const stage = stages[current];
    els.stageSelect.value = String(current);
    els.stageSlider.value = String(current);
    els.statusPill.textContent = stage.label;
    els.gridMetric.textContent = String(stage.grid ?? "-");
    els.widthMetric.textContent = Array.isArray(stage.width) ? JSON.stringify(stage.width) : "-";
    els.rmseMetric.textContent = fmt(stage.rmse, 4);
    els.maxResidualMetric.textContent = fmt(stage.maxAbsResidual, 4);
    els.predictionCaption.textContent = stage.label;
  }

  function drawStageVisuals(index, targetEls) {
    const stages = data.stages || [];
    if (!stages.length) {
      drawHeatmap(targetEls.truthCanvas, data.truthZ || []);
      drawSurface(targetEls.truthCurveCanvas, data.truthZ || []);
      drawHeatmap(targetEls.predCanvas, []);
      drawSurface(targetEls.predCurveCanvas, []);
      drawHeatmap(targetEls.residualCanvas, [], { symmetric: true, diverging: true });
      drawSurface(targetEls.residualCurveCanvas, [], { symmetric: true, diverging: true });
      drawLoss(targetEls.lossCanvas, [], []);
      if (targetEls.formulaBox) targetEls.formulaBox.textContent = "";
      return;
    }
    const stage = stages[Math.max(0, Math.min(index, stages.length - 1))];
    if (targetEls.formulaBox) targetEls.formulaBox.textContent = stage.formula || "numeric KAN";
    if (stage.graphImage && targetEls.graphImage) {
      targetEls.graphImage.src = `${stage.graphImage}?v=${encodeURIComponent(data.generatedAt || "")}`;
    }
    drawHeatmap(targetEls.truthCanvas, data.truthZ);
    drawSurface(targetEls.truthCurveCanvas, data.truthZ);
    drawHeatmap(targetEls.predCanvas, stage.predZ);
    drawSurface(targetEls.predCurveCanvas, stage.predZ);
    drawHeatmap(targetEls.residualCanvas, stage.residualZ, { symmetric: true, diverging: true });
    drawSurface(targetEls.residualCurveCanvas, stage.residualZ, { symmetric: true, diverging: true });
    drawLoss(targetEls.lossCanvas, stage.trainLoss, stage.testLoss);
  }

  function renderImmediate(index) {
    const stages = data.stages || [];
    clearOverlays();
    setBaseHidden(false);
    if (!stages.length) {
      drawStageVisuals(index, els);
      els.statusPill.textContent = "Waiting for artifact data";
      return;
    }
    setStageControls(index);
    drawStageVisuals(index, els);
  }

  function clearOverlays() {
    activeOverlays.forEach((element) => element.remove());
    activeOverlays = [];
  }

  function stageBaseElements() {
    return [
      els.truthCanvas,
      els.truthCurveCanvas,
      els.predCanvas,
      els.predCurveCanvas,
      els.residualCanvas,
      els.residualCurveCanvas,
      els.lossCanvas,
      els.graphImage,
      els.formulaBox
    ].filter(Boolean);
  }

  function setBaseHidden(hidden) {
    stageBaseElements().forEach((element) => {
      element.style.visibility = hidden ? "hidden" : "";
    });
  }

  function overlayBase(source) {
    const rect = source.getBoundingClientRect();
    return {
      position: "fixed",
      left: `${rect.left}px`,
      top: `${rect.top}px`,
      width: `${rect.width}px`,
      height: `${rect.height}px`,
      opacity: "0",
      pointerEvents: "none",
      zIndex: "1000",
      transform: "translateX(0)",
      transition: "opacity 260ms ease, transform 260ms ease"
    };
  }

  function createCanvasOverlay(source, snapshot = false) {
    const overlay = document.createElement("canvas");
    Object.assign(overlay.style, overlayBase(source));
    if (snapshot) {
      overlay.width = source.width;
      overlay.height = source.height;
      overlay.getContext("2d").drawImage(source, 0, 0);
    }
    document.body.append(overlay);
    activeOverlays.push(overlay);
    return overlay;
  }

  function createImageOverlay(source, snapshot = false) {
    const overlay = document.createElement("img");
    Object.assign(overlay.style, overlayBase(source), {
      objectFit: "contain",
      background: "#f9fafb"
    });
    if (snapshot) overlay.src = source.currentSrc || source.src || "";
    document.body.append(overlay);
    activeOverlays.push(overlay);
    return overlay;
  }

  function createFormulaOverlay(source, snapshot = false) {
    const overlay = document.createElement("pre");
    Object.assign(overlay.style, overlayBase(source), {
      margin: "0",
      overflow: "auto",
      padding: window.getComputedStyle(source).padding,
      color: window.getComputedStyle(source).color,
      background: window.getComputedStyle(source).backgroundColor,
      font: window.getComputedStyle(source).font,
      whiteSpace: "pre-wrap"
    });
    if (snapshot) overlay.textContent = source.textContent;
    document.body.append(overlay);
    activeOverlays.push(overlay);
    return overlay;
  }

  function createOverlayTargets(snapshot = false) {
    return {
      truthCanvas: createCanvasOverlay(els.truthCanvas, snapshot),
      truthCurveCanvas: createCanvasOverlay(els.truthCurveCanvas, snapshot),
      predCanvas: createCanvasOverlay(els.predCanvas, snapshot),
      predCurveCanvas: createCanvasOverlay(els.predCurveCanvas, snapshot),
      residualCanvas: createCanvasOverlay(els.residualCanvas, snapshot),
      residualCurveCanvas: createCanvasOverlay(els.residualCurveCanvas, snapshot),
      lossCanvas: createCanvasOverlay(els.lossCanvas, snapshot),
      graphImage: createImageOverlay(els.graphImage, snapshot),
      formulaBox: createFormulaOverlay(els.formulaBox, snapshot)
    };
  }

  function render(index, options = {}) {
    const animate = options.animate !== false;
    if (!animate) {
      renderToken += 1;
      renderImmediate(index);
      return;
    }

    if (!(data.stages || []).length) {
      renderImmediate(index);
      return;
    }
    const token = renderToken + 1;
    renderToken = token;
    clearOverlays();
    const outgoing = Object.values(createOverlayTargets(true));
    outgoing.forEach((element) => {
      element.classList.add("stage-outgoing");
      element.style.opacity = "1";
      element.style.zIndex = "1001";
    });
    setBaseHidden(true);
    setStageControls(index);
    const incomingTargets = createOverlayTargets(false);
    const incoming = Object.values(incomingTargets);
    incoming.forEach((element) => {
      element.classList.add("stage-incoming");
      element.style.transform = "translateX(12px)";
      element.style.zIndex = "1002";
    });
    drawStageVisuals(index, incomingTargets);
    window.requestAnimationFrame(() => {
      if (token !== renderToken) return;
      incoming.forEach((element) => {
        element.style.opacity = "1";
        element.style.transform = "translateX(0)";
      });
      outgoing.forEach((element) => {
        element.style.opacity = "0";
        element.style.transform = "translateX(-12px)";
      });
    });
    window.setTimeout(() => {
      if (token !== renderToken) return;
      renderImmediate(index);
    }, 270);
  }

  function populateStages(nextIndex = 0, options = {}) {
    const stages = data.stages || [];
    els.stageSelect.innerHTML = "";
    stages.forEach((stage, index) => {
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = stage.label;
      els.stageSelect.append(option);
    });
    els.stageSlider.max = String(Math.max(0, stages.length - 1));
    els.playButton.disabled = !stages.length;
    render(Math.min(nextIndex, Math.max(0, stages.length - 1)), options);
  }

  function setData(payload, message, nextIndex = 0, options = {}) {
    data = payload || { stages: [] };
    els.functionStatus.textContent = message || data.source?.function || "Artifact loaded.";
    if (data.source?.function) els.functionInput.value = data.source.function;
    updateFunctionPreview();
    populateStages(nextIndex, options);
  }

  function populateExamples() {
    els.exampleSelect.innerHTML = "";
    if (!examples.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No precomputed examples";
      els.exampleSelect.append(option);
      return;
    }
    examples.forEach((example, index) => {
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = example.label;
      els.exampleSelect.append(option);
    });
    const match = examples.findIndex((example) => example.expression === data.source?.function);
    els.exampleSelect.value = String(match >= 0 ? match : 0);
  }

  async function pollJob(jobId) {
    const response = await fetch(`/api/jobs/${jobId}`);
    const job = await response.json();
    if (!response.ok) throw new Error(job.error || "Could not read training job.");
    if (job.payload) {
      const nextIndex = Math.max(0, (job.payload.stages || []).length - 1);
      setData(job.payload, job.message, nextIndex);
    } else {
      els.functionStatus.textContent = job.message || job.status;
    }
    if (job.status === "done") {
      clearInterval(pollTimer);
      pollTimer = null;
      els.trainButton.disabled = false;
      els.functionStatus.textContent = "Live training complete.";
    }
    if (job.status === "error") {
      clearInterval(pollTimer);
      pollTimer = null;
      els.trainButton.disabled = false;
      els.functionStatus.textContent = job.error || job.message || "Training failed.";
    }
  }

  async function trainLive() {
    if (pollTimer) clearInterval(pollTimer);
    els.trainButton.disabled = true;
    els.functionStatus.textContent = "Submitting local pykan training job...";
    try {
      const response = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          expression: els.functionInput.value,
          label: "Custom function"
        })
      });
      const job = await response.json();
      if (!response.ok) throw new Error(job.error || "Training request failed.");
      els.functionStatus.textContent = job.message;
      pollTimer = setInterval(() => {
        pollJob(job.id).catch((error) => {
          clearInterval(pollTimer);
          pollTimer = null;
          els.trainButton.disabled = false;
          els.functionStatus.textContent = error.message;
        });
      }, 1500);
      await pollJob(job.id);
    } catch (error) {
      els.trainButton.disabled = false;
      els.functionStatus.textContent =
        `${error.message} Start with: UV_CACHE_DIR=/tmp/uv-cache uv run python scripts/serve.py`;
    }
  }

  els.exampleSelect.addEventListener("change", (event) => {
    const example = examples[Number(event.target.value)];
    if (example?.artifact) setData(example.artifact, example.description || example.expression, 0);
  });
  els.functionInput.addEventListener("input", updateFunctionPreview);
  els.stageSelect.addEventListener("change", (event) => render(Number(event.target.value)));
  els.stageSlider.addEventListener("input", (event) => render(Number(event.target.value)));
  els.trainButton.addEventListener("click", trainLive);
  els.playButton.addEventListener("click", () => {
    const count = (data.stages || []).length;
    if (!count) return;
    if (timer) {
      clearInterval(timer);
      timer = null;
      els.playButton.textContent = "Play";
      return;
    }
    els.playButton.textContent = "Pause";
    timer = setInterval(() => {
      render((current + 1) % count);
    }, 2700);
  });
  window.addEventListener("resize", () => render(current, { animate: false }));
  window.addEventListener("resize", updateFunctionPreview);

  populateExamples();
  setData(data, "Examples are precomputed. Use Train live for a custom function.", 0, { animate: false });
})();
