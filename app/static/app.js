/* Olist Dispatch Desk — Client Controller (Test Set Audit + Benchmarks) */

const appState = {
  split: "Stratified",
  benchmarksLoaded: false,
  currentAuditIndex: 0,
};

const $ = (id) => document.getElementById(id);

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function fmtPct(v, digits = 2) {
  return `${(Number(v) * 100).toFixed(digits)}%`;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderDrivers(containerEl, drivers) {
  if (!drivers || !drivers.length) {
    containerEl.innerHTML = `<div class="card-sub">No strong individual deviations from training median.</div>`;
    return;
  }
  const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.impact)), 1.0);
  containerEl.innerHTML = drivers
    .map((d) => {
      const dir = d.impact >= 0 ? "up" : "down";
      const widthPct = Math.min(48, (Math.abs(d.impact) / maxAbs) * 48);
      const sign = d.impact >= 0 ? "+" : "";
      return `
        <div class="driver-row">
          <div class="driver-name">
            ${escapeHtml(d.label)}
            <span class="driver-val">${escapeHtml(d.value)}</span>
          </div>
          <div class="driver-track">
            <div class="driver-center"></div>
            <div class="driver-bar ${dir}" style="width:${widthPct.toFixed(1)}%"></div>
          </div>
          <div class="driver-delta ${dir}">${sign}${d.impact.toFixed(2)} ${d.unit}</div>
        </div>
      `;
    })
    .join("");
}

function updateVerdictVisual(prefix, pred) {
  const card = $(`${prefix}-verdict-card`);
  const isLate = Boolean(pred.predicted_late);
  card.classList.toggle("is-late", isLate);

  $(`${prefix}-model-meta`).textContent = `${pred.split.toUpperCase()} SPLIT · ${pred.model_name.toUpperCase()}`;
  $(`${prefix}-status-badge`).textContent = isLate ? "DELAY RISK FLAGGED" : "CLEARED — ON TIME";
  $(`${prefix}-score`).textContent = `${pred.probability_pct.toFixed(2)}%`;

  const fill = $(`${prefix}-meter-fill`);
  fill.style.width = `${Math.max(0, Math.min(100, pred.probability_pct))}%`;

  const marker = $(`${prefix}-meter-marker`);
  marker.style.left = `${Math.max(0, Math.min(100, pred.threshold_pct))}%`;
  $(`${prefix}-marker-tag`).textContent = `T ${pred.threshold_pct.toFixed(1)}%`;

  $(`${prefix}-threshold`).textContent = `${pred.threshold_pct.toFixed(2)}%`;
  const sign = pred.margin_pts >= 0 ? "+" : "";
  $(`${prefix}-margin`).textContent = `${sign}${pred.margin_pts.toFixed(2)} pts`;
  $(`${prefix}-model-short`).textContent = pred.model_name;
}

/* ==================== TEST SET AUDIT ==================== */

async function loadTestOrder(mode = "exact", index = null) {
  const params = new URLSearchParams({ split: appState.split, mode });
  if (mode === "exact" && index !== null) {
    params.set("index", String(index));
  }
  const data = await apiGet(`/api/test-order?${params.toString()}`);
  const m = data.manifest;
  appState.currentAuditIndex = m.index;
  $("audit-index").value = m.index;
  $("audit-order-id").textContent = `ORDER #${m.order_id_short} · IDX ${m.index}`;

  const manifestRows = [
    ["Purchase Timestamp", m.purchase_timestamp],
    ["Route (Seller -> Customer)", `${m.seller_state} (${m.seller_region}) -> ${m.customer_state} (${m.customer_region})`],
    ["Distance", m.distance_km !== null ? `${m.distance_km.toLocaleString()} km` : "Missing (imputed)"],
    ["Promised Delivery Window", `${m.estimated_delivery_days} days`],
    ["Seller Dispatch SLA", `${m.seller_shipping_limit_days} days`],
    ["Package Weight", m.total_weight_g !== null ? `${m.total_weight_g.toLocaleString()} g` : "Missing"],
    ["Order Subtotal / Freight", `R$ ${m.total_price.toFixed(2)} / R$ ${m.total_freight.toFixed(2)}`],
    ["Items / Payment", `${m.item_count} item(s) · ${m.payment_type}`],
    ["Product Category", m.category],
    ["Seller Hist. Late Rate", `${m.seller_late_rate_pct}%`],
    ["Route Hist. Late Rate", `${m.route_late_rate_pct}%`],
  ];
  $("audit-manifest").innerHTML = manifestRows
    .map(([k, v]) => `<div class="manifest-row"><span class="manifest-k">${k}</span><span class="manifest-v">${escapeHtml(v)}</span></div>`)
    .join("");

  updateVerdictVisual("audit", data.prediction);
  $("audit-attr-note").textContent =
    data.prediction.split === "Chronological"
      ? "Exact linear coefficient attribution in log-odds space"
      : "Random Forest feature ablation vs training median baseline (percentage points)";
  renderDrivers($("audit-drivers"), data.drivers);

  $("audit-masked").classList.remove("hidden");
  $("audit-revealed").classList.add("hidden");

  const gt = data.ground_truth;
  $("audit-truth-text").textContent = gt.actual_late ? "ARRIVED LATE (is_late = 1)" : "DELIVERED ON TIME (is_late = 0)";
  const chip = $("audit-outcome-tag");
  chip.textContent = gt.outcome_tag;
  chip.className = "outcome-chip mono " + (gt.outcome_tag.startsWith("True") ? "match" : "miss");
}

/* ==================== BENCHMARK TABLES ==================== */

async function loadBenchmarks() {
  if (appState.benchmarksLoaded) return;
  const data = await apiGet("/api/benchmarks");

  const cmBySplit = Object.fromEntries(data.confusion_matrix_counts.map((r) => [r.Split, r]));
  $("bench-test-cards").innerHTML = data.final_test_results
    .map((r) => {
      const cm = cmBySplit[r.Split];
      const totalLate = cm.True_Positive + cm.False_Negative;
      return `
        <div class="card">
          <div class="card-head">
            <h2>${escapeHtml(r.Split)} Held-Out Test — ${escapeHtml(r.Model)}</h2>
            <span class="mono card-sub">Threshold ${fmtPct(r.Threshold)}</span>
          </div>
          <div class="verdict-meta-row" style="border-top:none;padding-top:0;margin-bottom:6px">
            <div class="kpi-cell"><span class="kpi-k">Test PR-AUC (AP)</span><span class="kpi-v mono">${r.PR_AUC.toFixed(4)}</span></div>
            <div class="kpi-cell"><span class="kpi-k">Test ROC-AUC</span><span class="kpi-v mono">${r.ROC_AUC.toFixed(4)}</span></div>
            <div class="kpi-cell"><span class="kpi-k">Test F1 / Recall</span><span class="kpi-v mono">${r.F1.toFixed(4)} / ${fmtPct(r.Recall, 1)}</span></div>
          </div>
          <div class="cm-mini">
            <div class="cm-box"><div class="cm-label">True Negative (On-Time OK)</div><div class="cm-num">${cm.True_Negative.toLocaleString()}</div></div>
            <div class="cm-box err"><div class="cm-label">False Positive (False Alert)</div><div class="cm-num">${cm.False_Positive.toLocaleString()}</div></div>
            <div class="cm-box err"><div class="cm-label">False Negative (Missed Late)</div><div class="cm-num">${cm.False_Negative.toLocaleString()}</div></div>
            <div class="cm-box tp"><div class="cm-label">True Positive (Detected ${cm.True_Positive}/${totalLate})</div><div class="cm-num">${cm.True_Positive.toLocaleString()}</div></div>
          </div>
        </div>
      `;
    })
    .join("");

  const bestBySplit = {};
  for (const r of data.model_comparison) {
    if (!bestBySplit[r.Split] || r.PR_AUC > bestBySplit[r.Split].PR_AUC) {
      bestBySplit[r.Split] = r;
    }
  }
  $("tbl-model-comparison").innerHTML = `
    <thead>
      <tr>
        <th>Split</th><th>Model</th><th class="num">Threshold</th><th class="num">PR-AUC</th>
        <th class="num">ROC-AUC</th><th class="num">F1</th><th class="num">Precision</th>
        <th class="num">Recall</th><th class="num">Accuracy</th><th class="num">Fit (s)</th>
      </tr>
    </thead>
    <tbody>
      ${data.model_comparison
        .map((r) => {
          const isWin = bestBySplit[r.Split].Model === r.Model;
          return `
            <tr class="${isWin ? "winner-row" : ""}">
              <td>${escapeHtml(r.Split)}</td>
              <td>${escapeHtml(r.Model)}${isWin ? `<span class="badge-inline">SELECTED</span>` : ""}</td>
              <td class="num">${r.Threshold.toFixed(4)}</td>
              <td class="num">${r.PR_AUC.toFixed(4)}</td>
              <td class="num">${r.ROC_AUC.toFixed(4)}</td>
              <td class="num">${r.F1.toFixed(4)}</td>
              <td class="num">${fmtPct(r.Precision, 2)}</td>
              <td class="num">${fmtPct(r.Recall, 2)}</td>
              <td class="num">${fmtPct(r.Accuracy, 2)}</td>
              <td class="num">${r.Fit_seconds.toFixed(2)}</td>
            </tr>
          `;
        })
        .join("")}
    </tbody>
  `;

  $("tbl-imbalance").innerHTML = `
    <thead>
      <tr>
        <th>Model</th><th>Imbalance Method</th><th class="num">Threshold</th><th class="num">PR-AUC</th>
        <th class="num">ROC-AUC</th><th class="num">F1</th><th class="num">Precision</th><th class="num">Recall</th>
      </tr>
    </thead>
    <tbody>
      ${data.imbalance_comparison
        .map(
          (r) => `
        <tr>
          <td>${escapeHtml(r.Model)}</td>
          <td>${escapeHtml(r.Method)}</td>
          <td class="num">${r.Threshold.toFixed(4)}</td>
          <td class="num">${r.PR_AUC.toFixed(4)}</td>
          <td class="num">${r.ROC_AUC.toFixed(4)}</td>
          <td class="num">${r.F1.toFixed(4)}</td>
          <td class="num">${fmtPct(r.Precision, 2)}</td>
          <td class="num">${fmtPct(r.Recall, 2)}</td>
        </tr>
      `
        )
        .join("")}
    </tbody>
  `;

  appState.benchmarksLoaded = true;
}

/* ==================== INIT & EVENT WIRING ==================== */

async function init() {
  document.querySelectorAll(".tab").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => {
      const target = tabBtn.dataset.tab;
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.toggle("active", b === tabBtn);
        b.setAttribute("aria-selected", String(b === tabBtn));
      });
      document.querySelectorAll(".panel-view").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
      if (target === "benchmarks") {
        loadBenchmarks().catch(console.error);
      }
    });
  });

  document.querySelectorAll(".split-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      appState.split = btn.dataset.split;
      document.querySelectorAll(".split-btn").forEach((b) => b.classList.toggle("active", b === btn));
      loadTestOrder("exact", appState.currentAuditIndex).catch(console.error);
    });
  });

  $("btn-audit-load").addEventListener("click", () => {
    const idx = Math.max(0, Math.min(14470, Number($("audit-index").value) || 0));
    loadTestOrder("exact", idx).catch(console.error);
  });

  $("audit-index").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const idx = Math.max(0, Math.min(14470, Number($("audit-index").value) || 0));
      loadTestOrder("exact", idx).catch(console.error);
    }
  });

  document.querySelectorAll(".quick-picks button").forEach((btn) => {
    btn.addEventListener("click", () => {
      loadTestOrder(btn.dataset.mode).catch(console.error);
    });
  });

  $("btn-reveal-truth").addEventListener("click", () => {
    $("audit-masked").classList.remove("hidden");
    $("audit-masked").classList.add("hidden");
    $("audit-revealed").classList.remove("hidden");
  });

  await loadTestOrder("true_positive");
}

init().catch((err) => {
  console.error("Failed to initialize workbench:", err);
});
