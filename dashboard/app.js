/* NeuralBench Dashboard — NVIDIA-Style White/Black/Green Telemetry & Interactive Benchmarks */

const state = {
  hardware: null,
  roofline: null,
  enabledGpus: new Set(["t4", "a100_sxm", "h100_sxm"]),
  telemetryHistory: [], // {cpu, ram}
  lastMatmul: null,
  lastInference: null,
  selectedInfIdx: 0,
  lastBatch: null,
  kernels: [],
  rooflinePoints: [],
};

const VIEW_META = {
  overview: [
    "Compute & Benchmarking",
    "NeuralBench",
    "Matrix kernels, inference latency, and Roofline analysis for AI workloads.",
  ],
  matmul: [
    "Compute Kernels",
    "MatMul & Fusion",
    "Single-precision GEMM from naive loops to AVX2, INT8, BLAS, and CUDA.",
  ],
  roofline: [
    "Bottleneck Analysis",
    "Roofline Model",
    "Measured host ceiling plotted alongside reference NVIDIA GPU specs.",
  ],
  training: [
    "Model Training",
    "Training Lab",
    "Stream epoch loss, accuracy, and throughput over WebSocket.",
  ],
  inference: [
    "Serving Performance",
    "Inference Optimization",
    "Latency percentiles, quantization fidelity, and operator fusion.",
  ],
  batch: [
    "Throughput & Latency",
    "Batch & SLA",
    "Find the largest batch size that stays inside your p99 latency budget.",
  ],
  compare: [
    "Hardware Scaling",
    "CPU vs GPU",
    "Import real CUDA JSON results or review theoretical Roofline estimates.",
  ],
  kernels: [
    "Low-Level Source",
    "Kernel Lab",
    "Browse .cu and .cpp kernels and check SM occupancy and bank conflicts.",
  ],
  history: [
    "Saved Results",
    "Run History",
    "Local SQLite archive with JSON and CSV export.",
  ],
};

const $ = (id) => document.getElementById(id);

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fmtTime(ts) {
  if (!ts) return "--";
  return new Date(ts * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function fmtNum(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  return Number(v).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json();
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(300, rect.width || canvas.parentElement?.clientWidth || 640);
  const cssH = Number(canvas.getAttribute("height")) || 260;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, cssW, cssH);
  return { ctx, w: cssW, h: cssH };
}

/* ---------- Navigation ---------- */
function switchView(viewId) {
  document.querySelectorAll(".subnav-item").forEach((el) => el.classList.toggle("active", el.dataset.view === viewId));
  document.querySelectorAll(".view").forEach((el) => el.classList.toggle("active", el.id === `view-${viewId}`));
  const [eyebrow, title, sub] = VIEW_META[viewId] || VIEW_META.overview;
  $("heroEyebrow").textContent = eyebrow;
  $("pageTitle").textContent = title;
  $("pageSubtitle").textContent = sub;

  if (viewId === "overview") { drawTelemetryChart(); }
  if (viewId === "roofline") renderRoofline();
  if (viewId === "matmul" && state.lastMatmul) renderMatmulChart(state.lastMatmul);
  if (viewId === "inference" && state.lastInference) renderInferenceCharts(state.lastInference);
  if (viewId === "batch" && state.lastBatch) renderBatchChart(state.lastBatch);
  if (viewId === "compare" && state.lastMatmul) renderGpuProjection(state.lastMatmul.theoretical_gpu_projections);
  if (viewId === "kernels" && state.kernels.length === 0) loadKernels();
  if (viewId === "history") loadHistory();
}

document.querySelectorAll(".subnav-item").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});
document.querySelectorAll("[data-jump]").forEach((btn) => {
  btn.addEventListener("click", () => {
    switchView(btn.dataset.jump);
    const nav = document.querySelector(".subnav");
    if (nav) nav.scrollIntoView({ behavior: "smooth", block: "start" });
  });
});
document.querySelectorAll(".brand").forEach((a) => {
  a.addEventListener("click", (e) => { e.preventDefault(); switchView("overview"); window.scrollTo({ top: 0, behavior: "smooth" }); });
});

/* ---------- Overview & Hardware ---------- */
async function loadOverview(recalibrate = false) {
  if (recalibrate) {
    $("btnRecalibrate").disabled = true;
    $("btnRecalibrate").textContent = "Calibrating...";
    try {
      await api("/api/hardware?recalibrate=true");
    } finally {
      $("btnRecalibrate").disabled = false;
      $("btnRecalibrate").textContent = "Recalibrate";
    }
  }
  const data = await api("/api/overview");
  state.hardware = data.hardware;
  state.roofline = data.roofline;
  renderHardware(data.hardware);
  renderRecentRuns(data.recent_runs);
  buildRooflineToggles();
  renderRooflineTable();

  const latest = data.latest_by_category || {};
  if (latest.matmul && !state.lastMatmul) {
    const full = await api(`/api/runs/${latest.matmul.id}`);
    state.lastMatmul = full.payload;
    renderMatmulResults(full.payload);
    renderGpuProjection(full.payload.theoretical_gpu_projections);
  }
  if (latest.inference && !state.lastInference) {
    const full = await api(`/api/runs/${latest.inference.id}`);
    state.lastInference = full.payload;
    renderInferenceResults(full.payload);
  }
  if (latest.batch && !state.lastBatch) {
    const full = await api(`/api/runs/${latest.batch.id}`);
    state.lastBatch = full.payload;
    renderBatchResults(full.payload);
  }
  if (latest.cuda_import) {
    const full = await api(`/api/runs/${latest.cuda_import.id}`);
    renderImportedCuda(full);
  }
}

function renderHardware(hw) {
  const isCuda = hw.execution_mode === "cuda_gpu";
  const cpp = hw.toolchain.native_cpp || {};
  const cuda = hw.toolchain.native_cuda || {};
  $("sidebarMeta").textContent = `${hw.cpu.model} · ${hw.cpu.logical_cores} threads · ${hw.cpu.ram_total_gb} GB RAM`;
  $("stackHardwareBar").textContent = isCuda
    ? `${hw.torch.gpu_name} (${hw.torch.gpu_vram_gb} GB VRAM)  |  ${hw.cpu.model}`
    : `${hw.cpu.model} (${hw.cpu.logical_cores} threads)  |  CUDA ready via CMake & Colab`;

  const banner = $("modeBanner");
  const cmpBanner = $("compareBanner");
  if (isCuda) {
    const msg = `Running natively on ${escapeHtml(hw.torch.gpu_name)} (${hw.torch.gpu_vram_gb} GB VRAM, CC ${hw.torch.compute_capability}, ${hw.torch.gpu_sm_count} SMs).`;
    banner.textContent = msg;
    cmpBanner.textContent = msg;
  } else {
    const msg = `Host note: No discrete NVIDIA GPU or nvcc detected on this machine. Live runs use the compiled C++17 (OpenMP + AVX2+FMA) engine, NumPy BLAS, and PyTorch CPU.`;
    banner.textContent = msg;
    cmpBanner.textContent = msg;
  }

  const cal = hw.cpu_calibration || {};
  $("kpiPeakGflops").textContent = cal.peak_fp32_gflops ? fmtNum(cal.peak_fp32_gflops, 1) : "--";
  $("kpiDramBw").textContent = cal.sustained_dram_bw_gbps ? fmtNum(cal.sustained_dram_bw_gbps, 1) : "--";
  $("kpiRidge").textContent = cal.ridge_point_flops_per_byte ? fmtNum(cal.ridge_point_flops_per_byte, 2) : "--";

  const activeEngines = [cpp.available ? "C++" : null, cuda.available ? "CUDA" : null].filter(Boolean);
  $("kpiEngines").textContent = activeEngines.length ? activeEngines.join(" + ") : "Python";
  $("kpiEnginesSub").textContent = cpp.available
    ? `${cpp.compiler}, AVX2+FMA, ${cpp.openmp_threads} threads`
    : "Native library not built";

  const specs = [
    ["OS", `${hw.os}`],
    ["Processor", hw.cpu.model],
    ["Cores", `${hw.cpu.physical_cores} physical, ${hw.cpu.logical_cores} logical`],
    ["Memory", `${hw.cpu.ram_total_gb} GB (${hw.cpu.ram_available_gb} GB free)`],
    ["Python / NumPy", `${hw.python_version} / ${hw.numpy_version}`],
    ["PyTorch", `${hw.torch.version || "Missing"} (${hw.torch.active_device})`],
    ["C++ library", cpp.available ? `${cpp.compiler}, ${cpp.simd_lanes_fp32}-wide SIMD` : "Not built"],
    ["CUDA library", cuda.available ? cuda.name : "Not built on CPU host"],
  ];
  $("hwSpecList").innerHTML = specs.map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`).join("");
}

function renderRecentRuns(runs) {
  const body = $("recentRunsBody");
  if (!runs || !runs.length) {
    body.innerHTML = `<tr><td colspan="5" class="muted center">No runs recorded yet. Launch a benchmark above.</td></tr>`;
    return;
  }
  body.innerHTML = runs
    .map((r) => {
      const s = r.summary || {};
      const metric =
        r.category === "matmul" ? `${fmtNum(s.best_gflops, 1)} GFLOP/s (${s.top_speedup}×)` :
        r.category === "training" ? `${fmtNum(s.val_acc, 1)}% acc · ${fmtNum(s.samples_per_sec, 0)} s/s` :
        r.category === "inference" ? `${fmtNum(s.best_p50_ms, 3)} ms p50 (${s.max_speedup}×)` :
        r.category === "batch" ? `Peak bs=${s.peak_batch} (${fmtNum(s.peak_sps, 0)} s/s)` :
        JSON.stringify(s).slice(0, 48);
      return `<tr>
        <td><span class="badge badge-green">${escapeHtml(r.category)}</span></td>
        <td><strong>${escapeHtml(r.name)}</strong></td>
        <td>${escapeHtml(r.device)}</td>
        <td>${escapeHtml(metric)}</td>
        <td class="muted">${fmtTime(r.created_at)}</td>
      </tr>`;
    })
    .join("");
}

/* ---------- Live Telemetry ---------- */
async function pollTelemetry() {
  try {
    const t = await api("/api/telemetry");
    const utilEl = $("headerUtil");
    if (utilEl) utilEl.textContent = `CPU ${fmtNum(t.cpu_percent, 0)}% · RAM ${fmtNum(t.ram_percent, 0)}%`;
    state.telemetryHistory.push({ cpu: t.cpu_percent, ram: t.ram_percent });
    if (state.telemetryHistory.length > 48) state.telemetryHistory.shift();
    if ($("view-overview").classList.contains("active")) {
      drawTelemetryChart();
      drawCoreHeatmap(t.cpu_per_core || []);
    }
  } catch (_) {}
}

function drawTelemetryChart() {
  const { ctx, w, h } = setupCanvas($("telemetryCanvas"));
  const pad = { l: 40, r: 12, t: 18, b: 22 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  ctx.strokeStyle = "#e6e6e6";
  ctx.lineWidth = 1;
  ctx.font = "10.5px monospace";
  ctx.fillStyle = "#666666";
  [0, 25, 50, 75, 100].forEach((val) => {
    const y = pad.t + ph * (1 - val / 100);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(`${val}%`, 6, y + 3);
  });

  const hist = state.telemetryHistory;
  if (hist.length >= 2) {
    const drawLine = (key, color, fill) => {
      ctx.beginPath();
      hist.forEach((pt, i) => {
        const x = pad.l + (i / Math.max(47, hist.length - 1)) * pw;
        const y = pad.t + ph * (1 - Math.min(100, pt[key]) / 100);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.0;
      ctx.stroke();

      if (fill) {
        const lastX = pad.l + ((hist.length - 1) / Math.max(47, hist.length - 1)) * pw;
        ctx.lineTo(lastX, pad.t + ph);
        ctx.lineTo(pad.l, pad.t + ph);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
      }
    };
    drawLine("ram", "#333333", "rgba(0,0,0,0.04)");
    drawLine("cpu", "#76b900", "rgba(118,185,0,0.12)");
  }

  ctx.fillStyle = "#4a7500"; ctx.fillText("CPU %", pad.l + 4, 12);
  ctx.fillStyle = "#333333"; ctx.fillText("RAM %", pad.l + 54, 12);
}

function drawCoreHeatmap(cores) {
  const wrap = $("coreHeatmap");
  wrap.innerHTML = cores
    .map((pct, i) => {
      const alpha = Math.max(0.08, Math.min(0.75, pct / 100));
      const bg = pct > 80 ? `rgba(220,38,38,${alpha * 0.45})` : `rgba(118,185,0,${alpha * 0.55})`;
      return `<div class="core-cell" style="background:${bg};">C${i}<br/>${Math.round(pct)}%</div>`;
    })
    .join("");
}

/* ---------- MatMul & Fusion ---------- */
$("btnRunMatmul").addEventListener("click", async () => {
  const btn = $("btnRunMatmul");
  btn.disabled = true;
  $("mmStatus").textContent = "Running native kernels...";
  $("mmStatus").className = "tag tag-green";
  try {
    const payload = await api("/api/bench/matmul", {
      method: "POST",
      body: JSON.stringify({
        m: Number($("mmM").value),
        k: Number($("mmK").value),
        n: Number($("mmN").value),
        activation: $("mmAct").value,
        repeats: Number($("mmRepeats").value),
        include_naive: $("mmNaive").checked,
      }),
    });
    state.lastMatmul = payload;
    renderMatmulResults(payload);
    renderGpuProjection(payload.theoretical_gpu_projections);
    if ($("view-roofline").classList.contains("active")) renderRoofline();
    $("mmStatus").textContent = `Done · Run ${payload.run_id || ""}`;
    loadOverview(false).catch(() => {});
  } catch (err) {
    $("mmStatus").textContent = "Error";
    $("mmStatus").className = "tag badge-red";
    alert(err.message);
  } finally {
    btn.disabled = false;
  }
});

function renderMatmulResults(data) {
  $("mmKpis").style.display = "grid";
  const results = data.results || [];
  const bestGf = Math.max(...results.map((r) => r.achieved_gflops), 0);
  const bestMs = Math.min(...results.map((r) => r.elapsed_ms), 0);
  const topSp = Math.max(...results.map((r) => r.speedup_vs_baseline || 1), 1);
  $("mmPeakGflops").textContent = fmtNum(bestGf, 1);
  $("mmBestMs").textContent = fmtNum(bestMs, 3);
  $("mmTopSpeedup").textContent = `${fmtNum(topSp, 1)}×`;
  $("mmAi").textContent = fmtNum(data.arithmetic_intensity, 2);

  renderMatmulChart(data);

  $("mmTableBody").innerHTML = results
    .map((r) => {
      const devBadge = r.device === "cuda" ? "badge-green" : "badge-cyan";
      const errColor = r.error.max_abs_err > 0.1 ? "color:#b45309;font-weight:700" : "";
      return `<tr>
        <td><span class="badge">${escapeHtml(r.stage)}</span></td>
        <td><strong>${escapeHtml(r.label)}</strong></td>
        <td><span class="badge ${devBadge}">${escapeHtml(r.device.toUpperCase())}</span></td>
        <td>${fmtNum(r.elapsed_ms, 3)}</td>
        <td style="color:#4b7a00;font-weight:700">${fmtNum(r.achieved_gflops, 2)}</td>
        <td>${fmtNum(r.achieved_bw_gbps, 2)} GB/s</td>
        <td><strong>${fmtNum(r.speedup_vs_baseline, 1)}×</strong></td>
        <td>${fmtNum(r.roofline_utilization_pct, 1)}%</td>
        <td style="${errColor}">${r.error.max_abs_err.toExponential(2)}</td>
        <td style="${errColor}">${r.error.rel_l2_err.toExponential(2)}</td>
      </tr>`;
    })
    .join("");

  const extras = data.operator_microbenchmarks || [];
  $("mmMicroGrid").innerHTML = extras
    .map(
      (ex) => `<div class="micro-card">
        <h4>${escapeHtml(ex.op)}</h4>
        <div class="micro-row"><span>${escapeHtml(ex.baseline_label)}</span><span>${fmtNum(ex.baseline_ms, 3)} ms</span></div>
        <div class="micro-row"><span>${escapeHtml(ex.optimized_label)}</span><strong>${ex.speedup > 1 ? fmtNum(ex.optimized_ms, 3) + " ms" : ""}</strong></div>
        <div class="micro-row"><span>Speedup / Err</span><span>${ex.speedup > 1 ? `<strong>${fmtNum(ex.speedup, 2)}×</strong>` : "—"} · err=${ex.max_abs_err.toExponential(1)}</span></div>
      </div>`
    )
    .join("");
}

function renderMatmulChart(data) {
  const { ctx, w, h } = setupCanvas($("mmBarCanvas"));
  const rows = data.results || [];
  if (!rows.length) return;
  const maxVal = Math.max(...rows.map((r) => r.achieved_gflops), 1);
  const pad = { l: 220, r: 86, t: 18, b: 20 };
  const barAreaW = w - pad.l - pad.r;
  const rowH = (h - pad.t - pad.b) / rows.length;

  rows.forEach((r, i) => {
    const y = pad.t + i * rowH;
    const bh = Math.max(14, rowH * 0.62);
    const by = y + (rowH - bh) / 2;
    const bw = Math.max(3, (r.achieved_gflops / maxVal) * barAreaW);

    ctx.fillStyle = "#1a1a1a";
    ctx.font = "11.5px monospace";
    ctx.textAlign = "right";
    ctx.fillText(r.label.slice(0, 30), pad.l - 12, by + bh * 0.7);

    const color =
      r.device === "cuda" ? "#76b900" :
      r.backend.includes("AVX2") ? "#76b900" :
      r.backend.includes("PyTorch") ? "#1a1a1a" :
      r.backend.includes("BLAS") ? "#4a4a4a" :
      r.backend.includes("INT8") ? "#666666" :
      r.backend.includes("OpenMP") ? "#588900" : "#999999";

    ctx.fillStyle = "#f0f0f0";
    ctx.fillRect(pad.l, by, barAreaW, bh);
    ctx.fillStyle = color;
    ctx.fillRect(pad.l, by, bw, bh);

    ctx.textAlign = "left";
    ctx.fillStyle = "#000000";
    ctx.fillText(`${fmtNum(r.achieved_gflops, 1)} GF/s`, pad.l + bw + 8, by + bh * 0.7);
  });
  ctx.textAlign = "left";
}

/* ---------- Interactive Roofline Plot ---------- */
const GPU_COLORS = {
  t4: "#b45309",
  l4: "#be123c",
  rtx4090: "#6d28d9",
  a100_sxm: "#007396",
  h100_sxm: "#0f172a",
};

function buildRooflineToggles() {
  if (!state.roofline) return;
  const wrap = $("rooflineToggles");
  wrap.innerHTML = state.roofline.reference_gpus
    .map(
      (g) => `<button class="chip-btn ${state.enabledGpus.has(g.id) ? "on" : ""}" data-gpuid="${g.id}">${escapeHtml(g.name)}</button>`
    )
    .join("");
  wrap.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.gpuid;
      if (state.enabledGpus.has(id)) state.enabledGpus.delete(id);
      else state.enabledGpus.add(id);
      btn.classList.toggle("on");
      renderRoofline();
    });
  });
}

function renderRooflineTable() {
  if (!state.roofline) return;
  const cpu = state.roofline.host_cpu;
  const rows = [
    `<tr>
      <td><strong>${escapeHtml(cpu.name)}</strong></td>
      <td><span class="badge badge-green">MEASURED</span></td>
      <td>${fmtNum(cpu.peak_fp32_gflops / 1000, 3)}</td>
      <td>${fmtNum(cpu.peak_bw_gbps, 1)}</td>
      <td>${fmtNum(cpu.ridge_point_fp32, 2)}</td>
      <td>System RAM</td>
    </tr>`,
    ...state.roofline.reference_gpus.map(
      (g) => `<tr>
        <td>${escapeHtml(g.name)} (${escapeHtml(g.architecture)})</td>
        <td><span class="badge badge-amber">THEORETICAL</span></td>
        <td>${fmtNum(g.peak_fp32_gflops / 1000, 1)}</td>
        <td>${fmtNum(g.peak_bw_gbps, 0)}</td>
        <td>${fmtNum(g.ridge_point_fp32, 2)}</td>
        <td>${g.vram_gb} GB</td>
      </tr>`
    ),
  ];
  $("rooflineTableBody").innerHTML = rows.join("");
}

function renderRoofline() {
  if (!state.roofline) return;
  const canvas = $("rooflineCanvas");
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 64, r: 24, t: 24, b: 46 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const minAI = 0.0625, maxAI = 1024;
  const minGF = 1, maxGF = 150000;
  const mapX = (ai) => pad.l + ((Math.log10(ai) - Math.log10(minAI)) / (Math.log10(maxAI) - Math.log10(minAI))) * pw;
  const mapY = (gf) => pad.t + (1 - (Math.log10(Math.max(gf, minGF)) - Math.log10(minGF)) / (Math.log10(maxGF) - Math.log10(minGF))) * ph;

  ctx.strokeStyle = "#e6e6e6";
  ctx.lineWidth = 1;
  ctx.font = "11px monospace";
  ctx.fillStyle = "#555555";
  [0.1, 1, 10, 100, 1000].forEach((ai) => {
    const x = mapX(ai);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(String(ai), x, h - pad.b + 18);
  });
  [1, 10, 100, 1000, 10000, 100000].forEach((gf) => {
    const y = mapY(gf);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(gf >= 1000 ? `${gf / 1000}T` : `${gf}G`, pad.l - 8, y + 3);
  });

  ctx.strokeStyle = "#1a1a1a";
  ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, h - pad.b); ctx.lineTo(w - pad.r, h - pad.b); ctx.stroke();

  ctx.textAlign = "center";
  ctx.fillStyle = "#1a1a1a";
  ctx.fillText("Arithmetic Intensity (FLOP / Byte, log scale)", pad.l + pw / 2, h - 10);
  ctx.save();
  ctx.translate(18, pad.t + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Performance (FLOP/s, log scale)", 0, 0);
  ctx.restore();

  const drawCurve = (curve, color, dashed, label, ridge) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = dashed ? 2.0 : 3.2;
    if (dashed) ctx.setLineDash([7, 4]);
    ctx.beginPath();
    curve.forEach((pt, idx) => {
      const x = mapX(pt.ai);
      const y = mapY(pt.gflops);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
    const last = curve[curve.length - 1];
    ctx.fillStyle = color;
    ctx.textAlign = "right";
    ctx.font = "bold 10.5px monospace";
    ctx.fillText(`${label} (ridge ${ridge})`, mapX(last.ai) - 4, mapY(last.gflops) - 6);
    ctx.restore();
  };

  state.roofline.reference_gpus.forEach((g) => {
    if (state.enabledGpus.has(g.id)) {
      drawCurve(g.curve_fp32, GPU_COLORS[g.id] || "#b45309", true, `${g.name} [spec]`, g.ridge_point_fp32);
    }
  });
  const cpu = state.roofline.host_cpu;
  drawCurve(cpu.curve_fp32, "#76b900", false, "Host CPU [MEASURED]", cpu.ridge_point_fp32);

  state.rooflinePoints = [];
  if (state.lastMatmul && state.lastMatmul.results) {
    state.lastMatmul.results.forEach((r) => {
      const x = mapX(Math.max(minAI, Math.min(maxAI, r.arithmetic_intensity)));
      const y = mapY(Math.max(minGF, Math.min(maxGF, r.achieved_gflops)));
      ctx.beginPath();
      ctx.arc(x, y, 6.5, 0, Math.PI * 2);
      ctx.fillStyle = r.device === "cuda" ? "#76b900" : "#000000";
      ctx.fill();
      ctx.strokeStyle = "#76b900";
      ctx.lineWidth = 2;
      ctx.stroke();
      state.rooflinePoints.push({ x, y, r });
    });
  }
  ctx.textAlign = "left";
}

$("rooflineCanvas").addEventListener("mousemove", (ev) => {
  const rect = ev.target.getBoundingClientRect();
  const mx = ev.clientX - rect.left;
  const my = ev.clientY - rect.top;
  const tip = $("rooflineTooltip");
  const hit = state.rooflinePoints.find((p) => Math.hypot(p.x - mx, p.y - my) < 12);
  if (!hit) { tip.hidden = true; return; }
  const r = hit.r;
  tip.hidden = false;
  tip.style.left = `${Math.min(rect.width - 220, mx + 36)}px`;
  tip.style.top = `${Math.max(16, my + 48)}px`;
  tip.innerHTML = `<strong style="color:#96e000">${escapeHtml(r.label)}</strong><br/>AI: ${r.arithmetic_intensity} FLOP/B<br/>Achieved: ${r.achieved_gflops} GFLOP/s<br/>Util: ${r.roofline_utilization_pct}% (${r.bottleneck})`;
});
$("rooflineCanvas").addEventListener("mouseleave", () => { $("rooflineTooltip").hidden = true; });

/* ---------- Live WebSocket ML Training ---------- */
$("btnRunTrain").addEventListener("click", () => {
  const btn = $("btnRunTrain");
  btn.disabled = true;
  $("trStatus").textContent = "Connecting WebSocket...";
  $("trTableBody").innerHTML = "";
  $("trNumpyComparePanel").hidden = true;

  const epochs = [];
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/train`);

  ws.onopen = () => {
    $("trStatus").textContent = "Streaming live epochs...";
    ws.send(JSON.stringify({
      dataset: $("trDataset").value,
      arch: $("trArch").value,
      epochs: Number($("trEpochs").value),
      batch_size: Number($("trBatch").value),
      hidden_dim: Number($("trHidden").value),
      device: $("trDevice").value,
      include_numpy_baseline: $("trNumpy").checked,
      n_samples: 3200,
    }));
  };

  ws.onmessage = (msg) => {
    const ev = JSON.parse(msg.data);
    if (ev.type === "epoch") {
      epochs.push(ev.data);
      const r = ev.data;
      $("trValAcc").textContent = `${fmtNum(r.val_acc, 1)}%`;
      $("trSps").textContent = fmtNum(r.samples_per_sec, 0);
      $("trGflops").textContent = fmtNum(r.estimated_gflops, 2);
      $("trStatus").textContent = `Epoch ${r.epoch} / ${ev.total_epochs}`;
      $("trTableBody").innerHTML += `<tr>
        <td>${r.epoch}</td><td>${fmtNum(r.train_loss, 4)}</td><td>${fmtNum(r.val_loss, 4)}</td>
        <td>${fmtNum(r.train_acc, 1)}%</td><td style="color:#4b7a00;font-weight:700">${fmtNum(r.val_acc, 1)}%</td>
        <td>${fmtNum(r.epoch_ms, 1)}</td><td>${fmtNum(r.step_ms, 2)}</td>
        <td>${fmtNum(r.samples_per_sec, 0)}</td><td>${fmtNum(r.estimated_gflops, 2)}</td>
        <td>${fmtNum(r.grad_norm, 3)}</td>
      </tr>`;
      renderTrainCharts(epochs);
    } else if (ev.type === "complete") {
      const res = ev.data;
      $("trParams").textContent = res.model_stats.parameters.toLocaleString();
      $("trSize").textContent = `${res.model_stats.size_mb} MB · ${res.config.device.toUpperCase()}`;
      $("trStatus").textContent = `Complete (${fmtNum(res.total_training_ms, 0)} ms)`;
      if (res.numpy_baseline) {
        const npb = res.numpy_baseline;
        const ratio = res.avg_samples_per_sec / Math.max(npb.avg_samples_per_sec, 1);
        $("trNumpyComparePanel").hidden = false;
        $("trNumpyCompareBody").innerHTML = `<div class="micro-grid">
          <div class="micro-card"><h4>Pure NumPy 2-Layer MLP</h4><div class="micro-row"><span>Throughput</span><span>${fmtNum(npb.avg_samples_per_sec, 0)} s/s</span></div><div class="micro-row"><span>Final Acc (${npb.epochs_run} ep)</span><span>${fmtNum(npb.final_acc, 1)}%</span></div></div>
          <div class="micro-card"><h4>PyTorch (${escapeHtml(res.config.arch.toUpperCase())})</h4><div class="micro-row"><span>Throughput</span><strong>${fmtNum(res.avg_samples_per_sec, 0)} s/s</strong></div><div class="micro-row"><span>Final Val Acc</span><strong>${fmtNum(res.final_val_acc, 1)}%</strong></div></div>
          <div class="micro-card"><h4>Throughput Ratio</h4><div class="micro-row"><span>PyTorch vs NumPy</span><strong>${fmtNum(ratio, 2)}×</strong></div><div class="micro-row"><span>Device</span><span>${escapeHtml(res.config.device.toUpperCase())}</span></div></div>
        </div>`;
      }
      ws.close();
      btn.disabled = false;
      loadOverview(false).catch(() => {});
    } else if (ev.type === "error") {
      $("trStatus").textContent = `Error: ${ev.detail}`;
      ws.close();
      btn.disabled = false;
    }
  };
  ws.onerror = () => { $("trStatus").textContent = "WebSocket error"; btn.disabled = false; };
});

function renderTrainCharts(epochs) {
  const plotDual = (canvasId, s1, s2, c1, c2, l1, l2, suffix = "") => {
    const { ctx, w, h } = setupCanvas($(canvasId));
    if (!epochs.length) return;
    const pad = { l: 50, r: 16, t: 22, b: 26 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const vals = epochs.flatMap((e) => [e[s1], e[s2]]);
    const minV = Math.min(...vals) * 0.9;
    const maxV = Math.max(...vals, minV + 0.01) * 1.08;

    ctx.strokeStyle = "#e6e6e6"; ctx.font = "10.5px monospace"; ctx.fillStyle = "#555";
    for (let g = 0; g <= 4; g++) {
      const v = minV + ((maxV - minV) * g) / 4;
      const y = pad.t + ph * (1 - g / 4);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.fillText(fmtNum(v, suffix ? 0 : 2) + suffix, 6, y + 3);
    }

    const draw = (key, color) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2.6; ctx.beginPath();
      epochs.forEach((e, i) => {
        const x = pad.l + (epochs.length === 1 ? pw / 2 : (i / (epochs.length - 1)) * pw);
        const y = pad.t + ph * (1 - (e[key] - minV) / (maxV - minV));
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    draw(s1, c1);
    draw(s2, c2);
    ctx.fillStyle = c1; ctx.fillText(`● ${l1}`, pad.l + 6, 14);
    ctx.fillStyle = c2; ctx.fillText(`● ${l2}`, pad.l + 106, 14);
  };

  plotDual("trLossCanvas", "train_loss", "val_loss", "#007396", "#d97706", "Train Loss", "Val Loss");
  plotDual("trAccCanvas", "train_acc", "val_acc", "#007396", "#76b900", "Train Acc", "Val Acc", "%");
}

/* ---------- Inference Optimization ---------- */
$("btnRunInf").addEventListener("click", async () => {
  const btn = $("btnRunInf");
  btn.disabled = true;
  $("infStatus").textContent = "Profiling variants...";
  $("infStatus").className = "tag tag-green";
  try {
    const res = await api("/api/bench/inference", {
      method: "POST",
      body: JSON.stringify({
        arch: $("infArch").value,
        dataset: $("infDataset").value,
        hidden_dim: Number($("infHidden").value),
        batch_size: Number($("infBatch").value),
        iterations: Number($("infIters").value),
      }),
    });
    state.lastInference = res;
    state.selectedInfIdx = 0;
    renderInferenceResults(res);
    $("infStatus").textContent = `Best: ${res.max_speedup}× speedup`;
    loadOverview(false).catch(() => {});
  } catch (err) {
    $("infStatus").textContent = "Error";
    alert(err.message);
  } finally {
    btn.disabled = false;
  }
});

function renderInferenceResults(data) {
  const variants = (data.variants || []).filter((v) => !v.skipped);
  $("infTableBody").innerHTML = (data.variants || [])
    .map((v, idx) => {
      if (v.skipped) {
        return `<tr><td>${escapeHtml(v.label)}</td><td colspan="10" class="muted">Skipped: ${escapeHtml(v.reason)}</td></tr>`;
      }
      return `<tr class="clickable ${idx === state.selectedInfIdx ? "selected" : ""}" data-infidx="${idx}">
        <td><strong>${escapeHtml(v.label)}</strong></td>
        <td><span class="badge ${v.precision.includes("INT8") ? "badge-amber" : "badge-cyan"}">${escapeHtml(v.precision)}</span></td>
        <td style="color:#4b7a00;font-weight:700">${fmtNum(v.p50_ms, 3)}</td>
        <td>${fmtNum(v.p95_ms, 3)}</td>
        <td>${fmtNum(v.p99_ms, 3)}</td>
        <td>${fmtNum(v.tail_ratio_p99_p50, 2)}×</td>
        <td>${fmtNum(v.throughput_samples_per_sec, 0)}</td>
        <td><strong>${fmtNum(v.speedup_vs_baseline, 2)}×</strong></td>
        <td>${fmtNum(v.model_size_mb, 2)} (${v.compression_ratio}×)</td>
        <td>${fmtNum(v.drift_vs_fp32.cosine_similarity, 5)}</td>
        <td>${fmtNum(v.drift_vs_fp32.top1_agreement_pct, 1)}%</td>
      </tr>`;
    })
    .join("");

  $("infTableBody").querySelectorAll("tr.clickable").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.selectedInfIdx = Number(tr.dataset.infidx);
      renderInferenceResults(data);
    });
  });

  if (variants.length) renderInferenceCharts(data);
}

function renderInferenceCharts(data) {
  const variants = (data.variants || []).filter((v) => !v.skipped);
  if (!variants.length) return;

  const { ctx, w, h } = setupCanvas($("infBarCanvas"));
  const maxMs = Math.max(...variants.map((v) => v.p99_ms), 0.1);
  const pad = { l: 48, r: 16, t: 26, b: 54 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const groupW = pw / variants.length;

  ctx.strokeStyle = "#e6e6e6";
  [0, 0.5, 1].forEach((f) => {
    const y = pad.t + ph * (1 - f);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
  });

  ctx.font = "bold 10.5px monospace";
  ctx.fillStyle = "#5f9600"; ctx.fillText("■ p50 ms", pad.l, 15);
  ctx.fillStyle = "#b45309"; ctx.fillText("■ p99 ms", pad.l + 78, 15);

  variants.forEach((v, i) => {
    const gx = pad.l + i * groupW + groupW * 0.15;
    const bw = Math.max(12, groupW * 0.32);
    const h50 = (v.p50_ms / maxMs) * ph;
    const h99 = (v.p99_ms / maxMs) * ph;

    ctx.fillStyle = "#76b900";
    ctx.fillRect(gx, pad.t + ph - h50, bw, h50);
    ctx.fillStyle = "#d97706";
    ctx.fillRect(gx + bw + 4, pad.t + ph - h99, bw, h99);

    ctx.fillStyle = "#111";
    ctx.textAlign = "center";
    ctx.fillText(`${fmtNum(v.p50_ms, 2)}`, gx + bw / 2, pad.t + ph - h50 - 5);
    ctx.fillText(v.label.split(" ")[0].slice(0, 11), gx + bw, h - 22);
    ctx.fillStyle = "#666";
    ctx.fillText(v.precision, gx + bw, h - 8);
  });
  ctx.textAlign = "left";

  const chosen = data.variants[state.selectedInfIdx] || variants[0];
  const hist = chosen && !chosen.skipped ? chosen.histogram || [] : [];
  $("infHistSubtitle").textContent = chosen ? `${chosen.label} — mean=${chosen.mean_ms} ms, std=${chosen.std_ms} ms` : "";
  const hc = setupCanvas($("infHistCanvas"));
  if (!hist.length) return;
  const maxC = Math.max(...hist.map((b) => b.count), 1);
  const hpad = { l: 38, r: 14, t: 20, b: 30 };
  const hpw = hc.w - hpad.l - hpad.r;
  const hph = hc.h - hpad.t - hpad.b;
  const bw2 = hpw / hist.length;
  hist.forEach((b, i) => {
    const bh = (b.count / maxC) * hph;
    hc.ctx.fillStyle = "#007396";
    hc.ctx.fillRect(hpad.l + i * bw2 + 2, hpad.t + hph - bh, Math.max(4, bw2 - 4), bh);
  });
  hc.ctx.fillStyle = "#333"; hc.ctx.font = "10.5px monospace";
  hc.ctx.fillText(`${fmtNum(hist[0].from_ms, 2)} ms`, hpad.l, hc.h - 10);
  hc.ctx.textAlign = "right";
  hc.ctx.fillText(`${fmtNum(hist[hist.length - 1].to_ms, 2)} ms`, hc.w - hpad.r, hc.h - 10);
  hc.ctx.textAlign = "left";
}

/* ---------- Batch Sweep & SLA ---------- */
$("bsSla").addEventListener("input", () => {
  $("bsSlaVal").textContent = $("bsSla").value;
  if (state.lastBatch) {
    const sla = Number($("bsSla").value);
    const updated = {
      ...state.lastBatch,
      config: { ...state.lastBatch.config, sla_p99_ms: sla },
      sweep: state.lastBatch.sweep.map((r) => ({ ...r, meets_sla: r.p99_ms <= sla })),
    };
    const ok = updated.sweep.filter((r) => r.meets_sla);
    const best = ok.length ? ok.reduce((a, b) => (a.throughput_samples_per_sec > b.throughput_samples_per_sec ? a : b)) : null;
    updated.sla_optimal_batch = best ? best.batch_size : null;
    updated.sla_optimal_sps = best ? best.throughput_samples_per_sec : null;
    renderBatchResults(updated);
  }
});

$("btnRunBatch").addEventListener("click", async () => {
  const btn = $("btnRunBatch");
  btn.disabled = true;
  $("bsStatus").textContent = "Sweeping batch sizes...";
  try {
    const res = await api("/api/bench/batch", {
      method: "POST",
      body: JSON.stringify({
        arch: $("bsArch").value,
        dataset: $("bsDataset").value,
        sla_p99_ms: Number($("bsSla").value),
      }),
    });
    state.lastBatch = res;
    renderBatchResults(res);
    $("bsStatus").textContent = `Done (${res.sweep.length} sizes)`;
    loadOverview(false).catch(() => {});
  } catch (err) {
    $("bsStatus").textContent = "Error";
    alert(err.message);
  } finally {
    btn.disabled = false;
  }
});

function renderBatchResults(data) {
  $("bsPeakBatch").textContent = `bs = ${data.peak_throughput_batch}`;
  $("bsPeakSps").textContent = `${fmtNum(data.peak_throughput_sps, 0)} samples/s`;
  $("bsSlaBatch").textContent = data.sla_optimal_batch ? `bs = ${data.sla_optimal_batch}` : "None";
  $("bsSlaSps").textContent = data.sla_optimal_sps ? `${fmtNum(data.sla_optimal_sps, 0)} samples/s` : "No batch meets SLA";
  $("bsDevice").textContent = data.config.device.toUpperCase();

  $("bsTableBody").innerHTML = data.sweep
    .map(
      (r) => `<tr>
        <td><strong>${r.batch_size}</strong></td>
        <td>${fmtNum(r.mean_ms, 3)}</td><td>${fmtNum(r.p50_ms, 3)}</td>
        <td>${fmtNum(r.p95_ms, 3)}</td><td>${fmtNum(r.p99_ms, 3)}</td>
        <td>${fmtNum(r.per_sample_p50_ms, 4)}</td>
        <td style="color:#4b7a00;font-weight:700">${fmtNum(r.throughput_samples_per_sec, 0)}</td>
        <td>${fmtNum(r.achieved_gflops, 2)}</td><td>${fmtNum(r.rss_mb, 1)}</td>
        <td><span class="badge ${r.meets_sla ? "badge-green" : "badge-red"}">${r.meets_sla ? "PASS" : "OVER"}</span></td>
      </tr>`
    )
    .join("");

  renderBatchChart(data);
}

function renderBatchChart(data) {
  const { ctx, w, h } = setupCanvas($("bsChartCanvas"));
  const rows = data.sweep || [];
  if (!rows.length) return;
  const pad = { l: 62, r: 62, t: 28, b: 36 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const maxSps = Math.max(...rows.map((r) => r.throughput_samples_per_sec), 1);
  const sla = data.config.sla_p99_ms;
  const maxLat = Math.max(...rows.map((r) => r.p99_ms), sla * 1.15, 1);

  ctx.strokeStyle = "#e6e6e6";
  [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
    const y = pad.t + ph * (1 - f);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
  });

  const gw = pw / rows.length;
  rows.forEach((r, i) => {
    const bh = (r.throughput_samples_per_sec / maxSps) * ph;
    ctx.fillStyle = r.meets_sla ? "#76b900" : "#b91c1c";
    ctx.fillRect(pad.l + i * gw + gw * 0.18, pad.t + ph - bh, gw * 0.64, bh);
    ctx.fillStyle = "#1a1a1a"; ctx.font = "bold 10.5px monospace"; ctx.textAlign = "center";
    ctx.fillText(String(r.batch_size), pad.l + i * gw + gw / 2, h - 14);
  });

  ctx.strokeStyle = "#007396"; ctx.lineWidth = 2.6; ctx.beginPath();
  rows.forEach((r, i) => {
    const x = pad.l + i * gw + gw / 2;
    const y = pad.t + ph * (1 - r.p99_ms / maxLat);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const sy = pad.t + ph * (1 - sla / maxLat);
  ctx.save(); ctx.setLineDash([6, 4]); ctx.strokeStyle = "#d97706"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(pad.l, sy); ctx.lineTo(w - pad.r, sy); ctx.stroke(); ctx.restore();
  ctx.textAlign = "right"; ctx.fillStyle = "#b45309";
  ctx.fillText(`SLA ${sla}ms`, w - pad.r - 4, sy - 6);

  ctx.textAlign = "left"; ctx.fillStyle = "#4b7a00"; ctx.fillText("Samples/sec", 8, 16);
  ctx.textAlign = "right"; ctx.fillStyle = "#007396"; ctx.fillText(`p99 Latency (max ${fmtNum(maxLat, 0)}ms)`, w - 8, 16);
  ctx.textAlign = "left";
}

/* ---------- CPU vs GPU Compare & Import ---------- */
function renderGpuProjection(projs) {
  if (!projs || !projs.length) return;
  $("gpuProjTableBody").innerHTML = projs
    .map(
      (p) => `<tr>
        <td><strong>${escapeHtml(p.gpu_name)}</strong></td>
        <td>${escapeHtml(p.architecture)}</td>
        <td>${fmtNum(p.arithmetic_intensity, 2)}</td>
        <td><span class="badge ${p.bottleneck === "compute_bound" ? "badge-cyan" : "badge-amber"}">${escapeHtml(p.bottleneck)}</span></td>
        <td>${fmtNum(p.projected_gflops, 0)}</td>
        <td>${fmtNum(p.projected_ms, 3)}</td>
        <td style="color:#b45309;font-weight:700">${fmtNum(p.projected_speedup_vs_cpu, 1)}×</td>
        <td><span class="badge badge-amber">ESTIMATE</span></td>
      </tr>`
    )
    .join("");

  const { ctx, w, h } = setupCanvas($("gpuProjCanvas"));
  const pad = { l: 185, r: 92, t: 18, b: 22 };
  const pw = w - pad.l - pad.r;
  const maxSp = Math.max(...projs.map((p) => p.projected_speedup_vs_cpu), 1);
  const rh = (h - pad.t - pad.b) / projs.length;
  projs.forEach((p, i) => {
    const bh = Math.max(15, rh * 0.6);
    const y = pad.t + i * rh + (rh - bh) / 2;
    const bw = Math.max(4, (p.projected_speedup_vs_cpu / maxSp) * pw);
    ctx.fillStyle = "#1a1a1a"; ctx.font = "11.5px monospace"; ctx.textAlign = "right";
    ctx.fillText(p.gpu_name, pad.l - 12, y + bh * 0.72);
    ctx.fillStyle = "#f2f2f2"; ctx.fillRect(pad.l, y, pw, bh);
    ctx.fillStyle = "#1a1a1a"; ctx.fillRect(pad.l, y, bw, bh);
    ctx.textAlign = "left"; ctx.fillStyle = "#333333";
    ctx.fillText(`~${fmtNum(p.projected_speedup_vs_cpu, 1)}× (est)`, pad.l + bw + 8, y + bh * 0.72);
  });
}

function renderImportedCuda(run) {
  const s = run.summary || {};
  $("measuredCompareWrap").innerHTML = `<div class="micro-card">
    <h4>${escapeHtml(run.name)} <span class="badge badge-green">MEASURED CUDA</span></h4>
    <div class="micro-row"><span>Device</span><span>${escapeHtml(run.device)}</span></div>
    <div class="micro-row"><span>Best GFLOP/s</span><strong>${fmtNum(s.best_gflops, 1)}</strong></div>
    <div class="micro-row"><span>Best Kernel ms</span><strong>${fmtNum(s.best_ms, 4)}</strong></div>
    <div class="micro-row"><span>Imported</span><span>${fmtTime(run.created_at)}</span></div>
  </div>`;
}

$("btnImportCuda").addEventListener("click", async () => {
  const file = $("cudaJsonFile").files[0];
  if (!file) { $("importedCudaStatus").textContent = "Choose a JSON file first."; return; }
  try {
    const parsed = JSON.parse(await file.text());
    const saved = await api("/api/compare/import", {
      method: "POST",
      body: JSON.stringify({
        name: parsed.name || file.name,
        device: parsed.device || "cuda",
        summary: parsed.summary || { best_gflops: 0, best_ms: 0 },
        payload: parsed.payload || parsed,
      }),
    });
    $("importedCudaStatus").textContent = `Imported run ${saved.id} into SQLite.`;
    renderImportedCuda(saved);
  } catch (err) {
    $("importedCudaStatus").textContent = `Import failed: ${err.message}`;
  }
});

/* ---------- CUDA Kernel Lab & Occupancy ---------- */
function highlightCpp(code) {
  let esc = escapeHtml(code);
  esc = esc.replace(/(\/\*[\s\S]*?\*\/|\/\/[^\n]*)/g, '<span class="tok-cm">$1</span>');
  esc = esc.replace(/\b(__global__|__device__|__shared__|__restrict__|__forceinline__|constexpr|inline|return|for|if|else|auto|struct|void|true|false)\b/g, '<span class="tok-kw">$1</span>');
  esc = esc.replace(/\b(float|double|int|int32_t|size_t|bool|MaxSumPair|__m256)\b/g, '<span class="tok-ty">$1</span>');
  esc = esc.replace(/(#\s*(?:pragma|if|else|endif|include)[^\n]*)/g, '<span class="tok-dir">$1</span>');
  return esc;
}

async function loadKernels() {
  const data = await api("/api/kernels");
  state.kernels = data.kernels || [];
  const sel = $("kernelSelect");
  sel.innerHTML = state.kernels.map((k, i) => `<option value="${i}">${escapeHtml(k.title)}</option>`).join("");
  sel.addEventListener("change", () => showKernel(Number(sel.value)));
  if (state.kernels.length) showKernel(0);
  updateOccupancy();
}

function showKernel(idx) {
  const k = state.kernels[idx];
  if (!k) return;
  $("kernelMeta").innerHTML = `<span class="badge badge-green">${escapeHtml(k.optimization_level)}</span><span class="badge badge-cyan">${escapeHtml(k.file)}</span><span>Target: ${escapeHtml(k.target_bottleneck)}</span>`;
  $("kernelSourceCode").innerHTML = highlightCpp(k.source);
}

async function updateOccupancy() {
  $("occThreadsVal").textContent = $("occThreads").value;
  $("occRegsVal").textContent = $("occRegs").value;
  $("occSmemVal").textContent = $("occSmem").value;
  $("occStrideVal").textContent = $("occStride").value;
  const res = await api("/api/kernels/occupancy", {
    method: "POST",
    body: JSON.stringify({
      gpu_id: $("occGpu").value,
      threads_per_block: Number($("occThreads").value),
      regs_per_thread: Number($("occRegs").value),
      shared_mem_per_block_bytes: Number($("occSmem").value),
      smem_stride_floats: Number($("occStride").value),
    }),
  });
  const bc = res.bank_conflict_analysis;
  const seen = new Set();
  const bankCells = bc.sample_banks
    .map((b) => {
      const dup = seen.has(b);
      seen.add(b);
      return `<div class="bank-cell ${dup || bc.conflict_ways > 1 ? "conflict" : "ok"}">${b}</div>`;
    })
    .join("");
  $("occResult").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:baseline;">
      <strong>Theoretical SM Occupancy</strong>
      <span style="font-family:var(--font-mono);font-size:22px;color:#4b7a00;font-weight:800">${res.occupancy_pct}%</span>
    </div>
    <div class="occ-bar-bg"><div class="occ-bar-fill" style="width:${Math.min(100, res.occupancy_pct)}%"></div></div>
    <div class="micro-row"><span>Active Warps / SM</span><strong>${res.active_warps_per_sm} / ${res.max_warps_per_sm}</strong></div>
    <div class="micro-row"><span>Active Blocks / SM</span><span>${res.active_blocks_per_sm}</span></div>
    <div class="micro-row"><span>Primary Limiter</span><span class="badge badge-amber">${escapeHtml(res.primary_limiter)}</span></div>
    <div class="micro-row" style="margin-top:8px;"><span>SMEM Bank Status (stride=${bc.stride_floats})</span><span class="badge ${bc.conflict_ways === 1 ? "badge-green" : "badge-red"}">${escapeHtml(bc.status)} (${bc.effective_smem_bw_pct}% BW)</span></div>
    <div class="bank-strip">${bankCells}</div>
  `;
}

["occGpu", "occThreads", "occRegs", "occSmem", "occStride"].forEach((id) => {
  $(id).addEventListener("input", updateOccupancy);
});

/* ---------- Run History ---------- */
async function loadHistory() {
  const cat = $("histFilter").value;
  const url = cat ? `/api/runs?category=${encodeURIComponent(cat)}` : "/api/runs";
  const data = await api(url);
  const runs = data.runs || [];
  if (!runs.length) {
    $("historyTableBody").innerHTML = `<tr><td colspan="8" class="muted center">No persisted runs match this filter.</td></tr>`;
    return;
  }
  $("historyTableBody").innerHTML = runs
    .map(
      (r) => `<tr>
        <td>${escapeHtml(r.id)}</td>
        <td><span class="badge badge-green">${escapeHtml(r.category)}</span></td>
        <td><strong>${escapeHtml(r.name)}</strong></td>
        <td>${escapeHtml(r.device)}</td>
        <td><span class="badge ${r.is_imported ? "badge-green" : ""}">${r.is_imported ? "IMPORTED" : "LOCAL"}</span></td>
        <td class="muted">${escapeHtml(JSON.stringify(r.summary).slice(0, 56))}</td>
        <td class="muted">${fmtTime(r.created_at)}</td>
        <td>
          <a class="btn-outline-dark btn-sm" href="/api/runs/${r.id}/export?fmt=json" download>JSON</a>
          <a class="btn-outline-dark btn-sm" href="/api/runs/${r.id}/export?fmt=csv" download>CSV</a>
          <button class="btn-danger btn-sm" data-del="${r.id}">Del</button>
        </td>
      </tr>`
    )
    .join("");
  $("historyTableBody").querySelectorAll("[data-del]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/runs/${btn.dataset.del}`, { method: "DELETE" });
      loadHistory();
    });
  });
}

$("histFilter").addEventListener("change", loadHistory);
$("btnRefreshHistory").addEventListener("click", loadHistory);
$("btnRecalibrate").addEventListener("click", () => loadOverview(true));

window.addEventListener("resize", () => {
  if ($("view-overview").classList.contains("active")) drawTelemetryChart();
  if ($("view-roofline").classList.contains("active")) renderRoofline();
  if ($("view-matmul").classList.contains("active") && state.lastMatmul) renderMatmulChart(state.lastMatmul);
  if ($("view-batch").classList.contains("active") && state.lastBatch) renderBatchChart(state.lastBatch);
  if ($("view-inference").classList.contains("active") && state.lastInference) renderInferenceCharts(state.lastInference);
});

/* Boot */
(async function init() {
  try {
    await loadOverview(false);
    pollTelemetry();
    setInterval(pollTelemetry, 1500);
  } catch (err) {
    console.error("NeuralBench init failed:", err);
    $("modeBanner").textContent = `Initialization error: ${err.message}`;
  }
})();
