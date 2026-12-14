const API_BASE = "";

let pickerMap = null;
let pickerMarker = null;
let mainMap = null;
let mainMarkersLayer = null;
let lastCreatedTrackingCode = "";

const LABEL_COLORS = {
  Pothole: "#ef4444",
  Crack: "#f59e0b",
  Normal: "#10b981",
};

function labelBadgeClass(label) {
  if (label === "Pothole") return "badge-pothole";
  if (label === "Crack") return "badge-crack";
  return "badge-normal";
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// Navigation Tabs
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    switchTab(btn.dataset.tab);
  });
});

function switchTab(tabName) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));

  if (tabName === "map") {
    initMainMap();
    setTimeout(() => mainMap && mainMap.invalidateSize(), 100);
    loadReports();
  } else if (tabName === "report") {
    setTimeout(() => pickerMap && pickerMap.invalidateSize(), 100);
  } else if (tabName === "track") {
    loadReportsForSelect();
  }
}

// Picker Map
function initPickerMap() {
  const lat = parseFloat(document.getElementById("lat-input").value) || 23.8103;
  const lng = parseFloat(document.getElementById("lng-input").value) || 90.4125;
  pickerMap = L.map("picker-map").setView([lat, lng], 13);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(pickerMap);

  pickerMarker = L.marker([lat, lng], { draggable: true }).addTo(pickerMap);

  const syncCoords = (latlng) => {
    document.getElementById("lat-input").value = latlng.lat.toFixed(6);
    document.getElementById("lng-input").value = latlng.lng.toFixed(6);
  };

  pickerMap.on("click", (e) => {
    pickerMarker.setLatLng(e.latlng);
    syncCoords(e.latlng);
  });
  pickerMarker.on("dragend", () => syncCoords(pickerMarker.getLatLng()));
}

function initMainMap() {
  if (mainMap) return;
  mainMap = L.map("main-map").setView([23.79, 90.39], 12);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(mainMap);
  mainMarkersLayer = L.layerGroup().addTo(mainMap);
}

// GPS button
document.getElementById("gps-btn").addEventListener("click", () => {
  if (!navigator.geolocation) {
    alert("Geolocation is not supported by your browser.");
    return;
  }
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      const { latitude, longitude } = pos.coords;
      document.getElementById("lat-input").value = latitude.toFixed(6);
      document.getElementById("lng-input").value = longitude.toFixed(6);
      if (pickerMap && pickerMarker) {
        pickerMap.setView([latitude, longitude], 15);
        pickerMarker.setLatLng([latitude, longitude]);
      }
    },
    () => alert("Could not acquire GPS location. Please click directly on the map.")
  );
});

// Upload Zone & Instant CNN+ANN Preview
const uploadZone = document.getElementById("upload-zone");
const imageInput = document.getElementById("image-input");
const imagePreview = document.getElementById("image-preview");
const uploadPlaceholder = document.getElementById("upload-placeholder");

uploadZone.addEventListener("click", () => imageInput.click());
uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZone.classList.add("dragover");
});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("dragover"));
uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    imageInput.files = e.dataTransfer.files;
    handleImageSelected(e.dataTransfer.files[0]);
  }
});

imageInput.addEventListener("change", () => {
  if (imageInput.files.length > 0) {
    handleImageSelected(imageInput.files[0]);
  }
});

async function handleImageSelected(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    imagePreview.src = e.target.result;
    imagePreview.classList.remove("hidden");
    uploadPlaceholder.classList.add("hidden");
  };
  reader.readAsDataURL(file);

  const formData = new FormData();
  formData.append("image", file);

  try {
    const res = await fetch(`${API_BASE}/api/predict`, { method: "POST", body: formData });
    if (!res.ok) throw new Error("Prediction failed");
    const data = await res.json();
    renderAIPreview(data);
  } catch (err) {
    console.error(err);
  }
}

function renderAIPreview(data) {
  const box = document.getElementById("ai-preview-box");
  box.classList.remove("hidden");
  document.getElementById("ai-label").textContent = data.predicted_label;
  const sevBadge = document.getElementById("ai-severity-badge");
  sevBadge.textContent = `Severity: ${data.severity}`;
  sevBadge.className = `badge ${labelBadgeClass(data.predicted_label)}`;
  document.getElementById("ai-confidence").textContent = `${(data.confidence * 100).toFixed(1)}%`;

  const pP = Math.round((data.probabilities.Pothole || 0) * 100);
  const pC = Math.round((data.probabilities.Crack || 0) * 100);
  const pN = Math.round((data.probabilities.Normal || 0) * 100);

  document.getElementById("bar-pothole").style.width = `${pP}%`;
  document.getElementById("bar-crack").style.width = `${pC}%`;
  document.getElementById("bar-normal").style.width = `${pN}%`;
  document.getElementById("pct-pothole").textContent = `${pP}%`;
  document.getElementById("pct-crack").textContent = `${pC}%`;
  document.getElementById("pct-normal").textContent = `${pN}%`;
  document.getElementById("ai-recommendation").textContent = `${data.recommendation} (${data.inference_ms} ms)`;
}

// Submit Report
document.getElementById("report-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("submit-btn");
  btn.disabled = true;
  btn.textContent = "Analyzing & Submitting...";

  try {
    const formData = new FormData(e.target);
    const res = await fetch(`${API_BASE}/api/reports`, { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Submission failed");
    }
    const created = await res.json();
    lastCreatedTrackingCode = created.tracking_code;
    document.getElementById("created-tracking-code").textContent = created.tracking_code;
    document.getElementById("submit-success").classList.remove("hidden");
    await loadAnalytics();
    await loadReports();
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Submit Damage Report";
  }
});

document.getElementById("goto-track-btn").addEventListener("click", () => {
  if (lastCreatedTrackingCode) {
    switchTab("track");
    document.getElementById("track-input").value = lastCreatedTrackingCode;
    fetchAndRenderTracking(lastCreatedTrackingCode);
  }
});

// Analytics KPIs
async function loadAnalytics() {
  try {
    const res = await fetch(`${API_BASE}/api/analytics`);
    const data = await res.json();
    document.getElementById("kpi-total").textContent = data.total_reports;
    document.getElementById("kpi-pothole").textContent = data.by_label.Pothole || 0;
    document.getElementById("kpi-crack").textContent = data.by_label.Crack || 0;
    document.getElementById("kpi-normal").textContent = data.by_label.Normal || 0;
    document.getElementById("kpi-confidence").textContent =
      data.total_reports > 0 ? `${(data.avg_confidence * 100).toFixed(1)}%` : "—";
  } catch (err) {
    console.error("Analytics load error", err);
  }
}

// Map + Reports List
async function loadReports() {
  const label = document.getElementById("filter-label").value;
  const status = document.getElementById("filter-status").value;
  const q = document.getElementById("filter-search").value.trim();

  const params = new URLSearchParams();
  if (label !== "All") params.set("label", label);
  if (status !== "All") params.set("status", status);
  if (q) params.set("q", q);

  try {
    const res = await fetch(`${API_BASE}/api/reports?${params.toString()}`);
    const reports = await res.json();
    renderReportsGrid(reports);
    renderMapMarkers(reports);
  } catch (err) {
    console.error("Failed loading reports", err);
  }
}

function renderMapMarkers(reports) {
  if (!mainMap || !mainMarkersLayer) return;
  mainMarkersLayer.clearLayers();
  const bounds = [];

  reports.forEach((r) => {
    const color = LABEL_COLORS[r.predicted_label] || "#3b82f6";
    const marker = L.circleMarker([r.latitude, r.longitude], {
      radius: 9,
      color: "#ffffff",
      weight: 2,
      fillColor: color,
      fillOpacity: 0.92,
    });
    const popupHtml = `
      <div style="min-width:210px;color:#0f172a">
        <img src="${escapeHtml(r.image_url)}" style="width:100%;height:110px;object-fit:cover;border-radius:6px;margin-bottom:6px;" />
        <strong>${escapeHtml(r.title)}</strong><br/>
        <span>Class: <b>${escapeHtml(r.predicted_label)}</b> (${(r.confidence * 100).toFixed(1)}%)</span><br/>
        <span>Status: <b>${escapeHtml(r.status)}</b> | Code: <code>${escapeHtml(r.tracking_code)}</code></span><br/>
        <small>${escapeHtml(r.address || `${r.latitude.toFixed(4)}, ${r.longitude.toFixed(4)}`)}</small>
      </div>
    `;
    marker.bindPopup(popupHtml);
    marker.addTo(mainMarkersLayer);
    bounds.push([r.latitude, r.longitude]);
  });

  if (bounds.length > 0) {
    mainMap.fitBounds(bounds, { padding: [36, 36], maxZoom: 14 });
  }
}

function renderReportsGrid(reports) {
  const grid = document.getElementById("reports-grid");
  document.getElementById("reports-count").textContent = `${reports.length} report(s)`;
  if (!reports.length) {
    grid.innerHTML = `<p class="muted">No matching road damage reports found.</p>`;
    return;
  }

  grid.innerHTML = reports
    .map(
      (r) => `
    <article class="report-card">
      <img src="${escapeHtml(r.image_url)}" alt="${escapeHtml(r.title)}" loading="lazy" />
      <div class="report-body">
        <div class="badge-row">
          <span class="badge ${labelBadgeClass(r.predicted_label)}">${escapeHtml(r.predicted_label)} ${(r.confidence * 100).toFixed(0)}%</span>
          <span class="badge badge-info">${escapeHtml(r.status)}</span>
        </div>
        <strong>${escapeHtml(r.title)}</strong>
        <span class="muted small">${escapeHtml(r.address || "Pinned on Map")}</span>
        <span class="small">Code: <code>${escapeHtml(r.tracking_code)}</code></span>
        <button class="btn btn-secondary btn-sm mt-xs" onclick="openTrack('${escapeHtml(r.tracking_code)}')">View Timeline</button>
      </div>
    </article>
  `
    )
    .join("");
}

window.openTrack = (code) => {
  switchTab("track");
  document.getElementById("track-input").value = code;
  fetchAndRenderTracking(code);
};

["filter-label", "filter-status"].forEach((id) =>
  document.getElementById(id).addEventListener("change", loadReports)
);
document.getElementById("filter-search").addEventListener("input", loadReports);
document.getElementById("refresh-map-btn").addEventListener("click", loadReports);

// Tracking & Admin Workflow
document.getElementById("track-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const code = document.getElementById("track-input").value.trim();
  if (code) fetchAndRenderTracking(code);
});

async function fetchAndRenderTracking(code) {
  const errEl = document.getElementById("track-error");
  const resEl = document.getElementById("track-result");
  errEl.classList.add("hidden");
  resEl.classList.add("hidden");

  try {
    const res = await fetch(`${API_BASE}/api/reports/track/${encodeURIComponent(code)}`);
    if (!res.ok) throw new Error("Tracking code not found.");
    const r = await res.json();

    document.getElementById("track-img").src = r.image_url;
    document.getElementById("track-code-badge").textContent = r.tracking_code;
    const lblBadge = document.getElementById("track-label-badge");
    lblBadge.textContent = `${r.predicted_label} (${(r.confidence * 100).toFixed(1)}%)`;
    lblBadge.className = `badge ${labelBadgeClass(r.predicted_label)}`;
    document.getElementById("track-status-badge").textContent = r.status;
    document.getElementById("track-title").textContent = r.title;
    document.getElementById("track-address").textContent = r.address || `${r.latitude}, ${r.longitude}`;
    document.getElementById("track-confidence").textContent = `Severity: ${r.severity} • Reporter: ${r.reporter_name}`;

    const timeline = document.getElementById("track-timeline");
    timeline.innerHTML = (r.history || [])
      .map(
        (h) => `
      <li>
        <strong>${escapeHtml(h.status)}</strong> <span class="muted small">(${new Date(h.created_at).toLocaleString()})</span>
        <p class="small">${escapeHtml(h.note)}</p>
        <span class="muted small">Updated by: ${escapeHtml(h.updated_by)}</span>
      </li>
    `
      )
      .join("");

    resEl.classList.remove("hidden");
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
}

async function loadReportsForSelect() {
  const sel = document.getElementById("admin-report-select");
  try {
    const res = await fetch(`${API_BASE}/api/reports`);
    const reports = await res.json();
    sel.innerHTML = reports
      .map((r) => `<option value="${r.id}">${escapeHtml(r.tracking_code)} — ${escapeHtml(r.title)} (${escapeHtml(r.status)})</option>`)
      .join("");
  } catch (err) {
    console.error(err);
  }
}

document.getElementById("admin-update-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const reportId = document.getElementById("admin-report-select").value;
  if (!reportId) return;
  const payload = {
    status: document.getElementById("admin-status-select").value,
    updated_by: document.getElementById("admin-by-input").value.trim() || "Municipal Engineer",
    note: document.getElementById("admin-note-input").value.trim(),
  };

  const msgEl = document.getElementById("admin-msg");
  try {
    const res = await fetch(`${API_BASE}/api/reports/${reportId}/status`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error("Update failed");
    const updated = await res.json();
    msgEl.textContent = `Updated ${updated.tracking_code} to "${updated.status}".`;
    document.getElementById("track-input").value = updated.tracking_code;
    await fetchAndRenderTracking(updated.tracking_code);
    await loadReportsForSelect();
    await loadAnalytics();
  } catch (err) {
    msgEl.textContent = err.message;
  }
});

// Model Info Tab
async function loadModelInfo() {
  try {
    const res = await fetch(`${API_BASE}/api/model-info`);
    const m = await res.json();
    document.getElementById("model-arch-badge").textContent = (m.architecture || "CNN_ANN").toUpperCase();
    document.getElementById("model-dataset-source").textContent = `Dataset: ${m.dataset_source || "Road Damage"}`;

    const summary = document.getElementById("model-metrics-summary");
    summary.innerHTML = `
      <div class="metric-tile"><span class="muted small">Test Accuracy</span><div><strong>${m.test_accuracy != null ? (m.test_accuracy * 100).toFixed(2) + "%" : "—"}</strong></div></div>
      <div class="metric-tile"><span class="muted small">Best Val Acc</span><div><strong>${m.best_val_accuracy != null ? (m.best_val_accuracy * 100).toFixed(2) + "%" : "—"}</strong></div></div>
      <div class="metric-tile"><span class="muted small">Input Shape</span><div><strong>${m.image_size || 128}×${m.image_size || 128}×3</strong></div></div>
    `;

    const report = m.classification_report || {};
    const rows = (m.class_names || ["Normal", "Crack", "Pothole"])
      .map((cls) => {
        const c = report[cls] || {};
        return `<tr>
          <td><strong>${escapeHtml(cls)}</strong></td>
          <td>${c.precision != null ? (c.precision * 100).toFixed(1) + "%" : "—"}</td>
          <td>${c.recall != null ? (c.recall * 100).toFixed(1) + "%" : "—"}</td>
          <td>${c["f1-score"] != null ? (c["f1-score"] * 100).toFixed(1) + "%" : "—"}</td>
          <td>${c.support != null ? c.support : "—"}</td>
        </tr>`;
      })
      .join("");

    document.getElementById("model-class-table").innerHTML = `
      <table class="metrics-table">
        <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  } catch (err) {
    console.error("Model info load error", err);
  }
}

// Init
window.addEventListener("DOMContentLoaded", () => {
  initPickerMap();
  loadAnalytics();
  loadModelInfo();
  loadReportsForSelect();
});
