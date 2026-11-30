window.__LLEVANT_TOKEN__ = __SESSION_TOKEN_JSON__;
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function apiFetch(url, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  if (window.__LLEVANT_TOKEN__) headers["X-Llevant-Token"] = window.__LLEVANT_TOKEN__;
  return fetch(url, Object.assign({}, opts, { headers }));
}
const THEMES = ["midnight", "daylight", "nordic", "graphite", "contrast"];
const RAMPS = {
  viridis: "linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)",
  turbo: "linear-gradient(90deg,#30123b,#28bbec,#a2fc3c,#fb8022,#7a0403)",
  inferno: "linear-gradient(90deg,#000004,#57106e,#bb3754,#f98e09,#fcffa4)",
  grey: "linear-gradient(90deg,#111827,#6b7280,#f9fafb)",
};
const state = {
  model: "fusion_hts_blanket",
  az: -40, el: 24, zoom: 1.0,
  bbox: null,
  materials: [],
  matColourMap: {},
  sliceExtent: null,
  slicePlot: null,
  rulerFirst: null,
  dragging: false, lastX: 0, lastY: 0,
  rafPending: false,
  mcnpExportText: "",
};
let renderCtrl = null, sliceCtrl = null, hiResTimer = null;

function applyTheme(name) {
  const valid = THEMES.includes(name) ? name : "midnight";
  document.documentElement.dataset.theme = valid;
  const sel = document.getElementById("themeSelect");
  if (sel && sel.value !== valid) sel.value = valid;
  document.querySelectorAll(".swatch-btn").forEach(b => b.classList.toggle("active", b.dataset.themePick === valid));
  try { localStorage.setItem("llevant_theme", valid); } catch (e) {}
}
applyTheme(document.documentElement.dataset.theme || "midnight");
document.getElementById("themeSelect").addEventListener("change", e => applyTheme(e.target.value));
document.querySelectorAll(".swatch-btn").forEach(b => b.addEventListener("click", () => applyTheme(b.dataset.themePick)));

function updateRampPreview() {
  const r = document.getElementById("rampSelect").value;
  document.getElementById("rampPreview").style.background = RAMPS[r] || RAMPS.viridis;
}
updateRampPreview();
document.getElementById("rampSelect").addEventListener("change", updateRampPreview);

function syncControlsUI() {
  const col = document.getElementById("colourSelect").value;
  document.querySelectorAll("#colourPills button").forEach(b => b.classList.toggle("active", b.dataset.colour === col));
  const cut = document.getElementById("cutSelect").value;
  document.querySelectorAll("#cutPills button").forEach(b => b.classList.toggle("active", b.dataset.cut === cut));
  const ax = document.getElementById("sliceAxis").value;
  document.querySelectorAll("#axisSeg button").forEach(b => b.classList.toggle("active", b.dataset.axis === ax));
  document.getElementById("quickOutline").classList.toggle("on", document.getElementById("chkOutline").checked);
  document.getElementById("quickAo").classList.toggle("on", document.getElementById("chkAo").checked);
  document.getElementById("quickOrtho").classList.toggle("on", document.getElementById("chkOrtho").checked);
  document.getElementById("quickVoid").classList.toggle("on", document.getElementById("chkVoid").checked);

  const ids = ["hideMatInput", "hideRuleInput", "isolateInput", "ghostInput", "universeInput", "levelInput", "cutBoxInput"];
  let count = ids.reduce((n, id) => n + (document.getElementById(id).value.trim() ? 1 : 0), 0);
  if (document.getElementById("chkOrtho").checked) count++;
  if (document.getElementById("chkVoid").checked) count++;
  if (document.getElementById("chkGpu").checked) count++;
  if (!document.getElementById("chkOutline").checked) count++;
  if (!document.getElementById("chkAo").checked) count++;
  const badge = document.getElementById("filterCount");
  badge.textContent = String(count);
  badge.classList.toggle("empty", count === 0);
}

const filterDrawer = document.getElementById("filterDrawer");
function toggleFilters(force) {
  const open = typeof force === "boolean" ? force : !filterDrawer.classList.contains("open");
  filterDrawer.classList.toggle("open", open);
  document.getElementById("btnToggleFilters").classList.toggle("chip-active", open);
}
document.getElementById("btnToggleFilters").addEventListener("click", ev => { ev.stopPropagation(); toggleFilters(); });
document.getElementById("filterHeaderRow").addEventListener("click", () => toggleFilters());

function switchTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".tab-body").forEach(b => b.classList.toggle("active", b.id === `tab-${name}`));
}
document.querySelectorAll(".tab").forEach(b => b.addEventListener("click", () => switchTab(b.dataset.tab)));

document.querySelectorAll("#wsTabs button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#wsTabs button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const ws = btn.dataset.ws;
    if (ws === "explore") switchTab("info");
    else if (ws === "qa") switchTab("volumes");
    else if (ws === "results") switchTab("field");
    else if (ws === "lost") switchTab("lost");
  });
});

document.querySelectorAll("#layoutSeg button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#layoutSeg button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("centerStage").dataset.layout = btn.dataset.layoutBtn;
  });
});

document.getElementById("btnToggleLeft").addEventListener("click", e => {
  const collapsed = document.getElementById("leftRail").classList.toggle("collapsed");
  e.currentTarget.classList.toggle("chip-active", !collapsed);
});
document.getElementById("btnToggleRight").addEventListener("click", e => {
  const collapsed = document.getElementById("rightRail").classList.toggle("collapsed");
  e.currentTarget.classList.toggle("chip-active", !collapsed);
});

// Resizable central splitter between 3D and 2D panes
(function initSplitter() {
  const sp = document.getElementById("viewSplitter");
  const st = document.getElementById("centerStage");
  const p3 = document.getElementById("pane3d");
  const p2 = document.getElementById("pane2d");
  let active = false;
  sp.addEventListener("pointerdown", e => { active = true; sp.setPointerCapture(e.pointerId); });
  sp.addEventListener("pointermove", e => {
    if (!active) return;
    const rect = st.getBoundingClientRect();
    const frac = Math.max(0.22, Math.min(0.78, (e.clientX - rect.left) / Math.max(1, rect.width)));
    p3.style.flex = `${frac.toFixed(3)} 1 0`;
    p2.style.flex = `${(1 - frac).toFixed(3)} 1 0`;
  });
  sp.addEventListener("pointerup", () => { active = false; });
})();

function commonParams() {
  const q = { model: state.model };
  const add = (id, key) => { const v = document.getElementById(id).value.trim(); if (v) q[key] = v; };
  add("universeInput", "universe");
  add("levelInput", "level");
  add("cutBoxInput", "cut_box");
  add("fieldPathInput", "field");
  if (q.field) {
    q.ramp = document.getElementById("rampSelect").value;
    q.scale_mode = document.getElementById("scaleModeSelect").value;
    q.opacity = document.getElementById("opacityInput").value.trim() || "1.0";
    add("tallyInput", "tally");
    add("tallyScoreInput", "score");
    add("tallyNuclideInput", "nuclide");
    add("tallyEnergyInput", "energy");
    add("tallyParticleInput", "particle");
    if (document.getElementById("chkFieldError").checked) q.error = "1";
  }
  return q;
}

async function fetchModels() {
  const r = await apiFetch("/api/models");
  const models = await r.json();
  const sel = document.getElementById("modelSelect");
  sel.innerHTML = models.map(m => `<option value="${esc(m.id)}">${esc(m.label)}</option>`).join("");
  sel.value = state.model;
}

function updateCodeBadge() {
  const sel = document.getElementById("modelSelect");
  const txt = (sel.options[sel.selectedIndex]?.textContent || state.model).toLowerCase();
  let tag = "CSG Model";
  if (txt.includes("openmc")) tag = "OpenMC XML";
  else if (txt.includes("tripoli")) tag = "TRIPOLI-4";
  else if (txt.includes("dragon")) tag = "DRAGON5 GEO";
  else if (txt.includes("mcnp") || txt.endsWith(".i")) tag = "MCNP Deck";
  document.getElementById("modelCodeBadge").textContent = tag;
}

function parseHiddenMats() {
  return document.getElementById("hideMatInput").value.split(/[\s,]+/).filter(Boolean);
}

function toggleHideMat(mid) {
  const list = parseHiddenMats();
  const s = String(mid);
  const idx = list.indexOf(s);
  if (idx >= 0) list.splice(idx, 1);
  else list.push(s);
  document.getElementById("hideMatInput").value = list.join(",");
  renderMaterialOutliner();
  requestRender("760x760");
}

function toggleRuleInput(id, rule) {
  const el = document.getElementById(id);
  el.value = el.value.trim() === rule ? "" : rule;
  renderMaterialOutliner();
  requestRender("760x760");
}

function renderMaterialOutliner() {
  const mats = state.materials || [];
  document.getElementById("matCountLbl").textContent = String(mats.length);
  const hidden = new Set(parseHiddenMats());
  const iso = document.getElementById("isolateInput").value.trim();
  const ghost = document.getElementById("ghostInput").value.trim();
  document.getElementById("matList").innerHTML = mats.map(m => {
    const mid = esc(m.material);
    const isH = hidden.has(String(m.material));
    const isI = iso === `m ${m.material}`;
    const isG = ghost === `m ${m.material}`;
    const dStr = Array.isArray(m.density) ? `${Number(m.density[0]).toFixed(2)} g/cc` : "";
    const col = /^#[0-9a-fA-F]{3,8}$/.test(String(m.colour || "")) ? m.colour : "#888";
    return `<div class="mat-row">
      <span class="mat-dot" style="background:${col}"></span>
      <div class="mat-meta">
        <div class="mat-name">m${mid} · ${esc(m.look || "mix")}</div>
        <div class="mat-sub">${Number(m.cells) || 0} cell${m.cells === 1 ? "" : "s"}${dStr ? " · " + esc(dStr) : ""}</div>
      </div>
      <div class="mat-acts">
        <button class="${isH ? "chip-active" : ""}" data-act="hide" data-mid="${mid}" title="Hide/show m${mid}">H</button>
        <button class="${isI ? "chip-active" : ""}" data-act="iso" data-mid="${mid}" title="Isolate m${mid}">I</button>
        <button class="${isG ? "chip-active" : ""}" data-act="ghost" data-mid="${mid}" title="Ghost m${mid}">G</button>
      </div>
    </div>`;
  }).join("");
  document.querySelectorAll("#matList .mat-acts button").forEach(btn => {
    btn.addEventListener("click", () => {
      const mid = btn.dataset.mid;
      if (btn.dataset.act === "hide") toggleHideMat(mid);
      else if (btn.dataset.act === "iso") toggleRuleInput("isolateInput", `m ${mid}`);
      else if (btn.dataset.act === "ghost") toggleRuleInput("ghostInput", `m ${mid}`);
    });
  });

  document.getElementById("matCards").innerHTML = mats.map(m => {
    const rPct = Math.round((Number(m.roughness) || 0) * 100);
    const mPct = Math.round((Number(m.metalness) || 0) * 100);
    const col = /^#[0-9a-fA-F]{3,8}$/.test(String(m.colour || "")) ? m.colour : "#888";
    return `<div class="seg-row">
      <div class="row-top">
        <span style="display:inline-flex;align-items:center;gap:6px">
          <span class="mat-dot" style="background:${col}"></span>
          <strong>m${esc(m.material)}</strong> <span class="muted">${esc(m.look || "")}</span>
        </span>
        <span class="mono muted">${Number(m.cells) || 0} cells</span>
      </div>
      <div class="mono muted" style="font-size:10px">rough ${rPct}% · metal ${mPct}%</div>
    </div>`;
  }).join("");
}

function renderKpis(inf, bbox) {
  const diag = (inf.diagnostics || []).length;
  const card = (k, v, cls = "") => `<div class="kpi ${cls}"><span class="k">${k}</span><span class="v">${v}</span></div>`;
  document.getElementById("kpiGrid").innerHTML =
    card("Cell", inf.cells) + card("Surf", inf.surfaces) + card("Univ", inf.universes) + card("Lat", inf.lattices) + card("Diag", diag, diag === 0 ? "ok" : "warn");
  document.getElementById("extentBadge").textContent = `${bbox.diag.toFixed(1)} cm`;
  const ax = ["X", "Y", "Z"];
  document.getElementById("boundsRows").innerHTML = ax.map((name, i) => {
    const lo = bbox.lo[i].toFixed(2), hi = bbox.hi[i].toFixed(2), span = (bbox.hi[i] - bbox.lo[i]).toFixed(2);
    return `<div><strong>${name}</strong> [${lo} .. ${hi}] <span class="muted">(${span} cm)</span></div>`;
  }).join("");
}

async function loadModelInfo() {
  updateCodeBadge();
  state.rulerFirst = null;
  document.getElementById("sliceOverlay").innerHTML = "";
  const u = document.getElementById("universeInput").value.trim();
  const r = await apiFetch(`/api/info?model=${encodeURIComponent(state.model)}&universe=${encodeURIComponent(u)}`);
  const d = await r.json();
  if (d.error) { document.getElementById("infoPre").textContent = "Error: " + d.error; return; }
  state.bbox = d.bbox;
  state.materials = d.materials || [];
  state.matColourMap = {};
  for (const m of state.materials) state.matColourMap[String(m.material)] = m.colour || "#38bdf8";
  updateSliceBounds();
  renderKpis(d.info, d.bbox);
  renderMaterialOutliner();
  const inf = d.info;
  document.getElementById("infoPre").textContent =
    `Model: ${d.path}\nCells: ${inf.cells} | Surfaces: ${inf.surfaces} | Universes: ${inf.universes} | Lattices: ${inf.lattices} | Diagnostics: ${inf.diagnostics.length}\n` +
    `Extent: [${d.bbox.lo.map(v=>v.toFixed(2)).join(", ")}] .. [${d.bbox.hi.map(v=>v.toFixed(2)).join(", ")}] cm\n\n` +
    (d.materials_text || JSON.stringify(d.materials, null, 2));
  requestRender("720x720");
  requestSlice("560x560");
}

function updateSliceBounds() {
  if (!state.bbox) return;
  const ax = document.getElementById("sliceAxis").value;
  const idx = ax === "x" ? 0 : ax === "y" ? 1 : 2;
  const sl = document.getElementById("sliceSlider");
  sl.min = state.bbox.lo[idx];
  sl.max = state.bbox.hi[idx];
  sl.step = Math.max(0.05, (state.bbox.hi[idx] - state.bbox.lo[idx]) / 120);
  sl.value = state.bbox.center[idx];
  document.getElementById("sliceOffsetLbl").textContent = parseFloat(sl.value).toFixed(2);
}

async function requestRender(size = "420x420") {
  syncControlsUI();
  if (renderCtrl) renderCtrl.abort();
  renderCtrl = new AbortController();
  const bar = document.getElementById("renderProgress");
  bar.classList.add("busy");
  const q = new URLSearchParams({
    ...commonParams(),
    az: state.az.toFixed(1), el: state.el.toFixed(1), zoom: state.zoom.toFixed(2), size,
    colour: document.getElementById("colourSelect").value,
    cut: document.getElementById("cutSelect").value,
    hide_mat: document.getElementById("hideMatInput").value.trim(),
    hide_rule: document.getElementById("hideRuleInput").value.trim(),
    isolate: document.getElementById("isolateInput").value.trim(),
    ghost: document.getElementById("ghostInput").value.trim(),
    ortho: document.getElementById("chkOrtho").checked ? "1" : "0",
    show_void: document.getElementById("chkVoid").checked ? "1" : "0",
    gpu: document.getElementById("chkGpu").checked ? "1" : "0",
    outline: document.getElementById("chkOutline").checked ? "1" : "0",
    ao: document.getElementById("chkAo").checked ? "1" : "0",
  });
  document.getElementById("camHud").textContent = `az=${state.az.toFixed(0)}° el=${state.el.toFixed(0)}° zoom=${state.zoom.toFixed(2)}x (${size})`;
  try {
    const resp = await apiFetch(`/api/render?${q}`, { signal: renderCtrl.signal });
    if (!resp.ok) {
      const err = await resp.json().catch(()=>({error: resp.statusText}));
      document.getElementById("renderTiming").textContent = err.error || "Error";
      return;
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const img = document.getElementById("img3d");
    const old = img.dataset.url;
    img.src = url;
    img.dataset.url = url;
    if (old) URL.revokeObjectURL(old);
    document.getElementById("renderTiming").textContent = `${resp.headers.get("X-Render-Ms") || "?"} ms (${size})`;
  } catch (e) {
    if (e && e.name === "AbortError") return;
    document.getElementById("renderTiming").textContent = (e && e.message) ? e.message : "Render error";
  }
  finally { bar.classList.remove("busy"); }
}

async function requestSlice(size = "560x560") {
  syncControlsUI();
  if (sliceCtrl) sliceCtrl.abort();
  sliceCtrl = new AbortController();
  const bar = document.getElementById("sliceProgress");
  bar.classList.add("busy");
  const q = new URLSearchParams({
    ...commonParams(),
    axis: document.getElementById("sliceAxis").value,
    offset: document.getElementById("sliceSlider").value,
    colour: document.getElementById("colourSelect").value,
    outline_by: document.getElementById("outlineSelect").value,
    size,
  });
  try {
    const resp = await apiFetch(`/api/slice?${q}`, { signal: sliceCtrl.signal });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ error: resp.statusText }));
      document.getElementById("sliceTiming").textContent = err.error || "Error";
      return;
    }
    const ext = resp.headers.get("X-Slice-Extent");
    const plt = resp.headers.get("X-Slice-Plot");
    if (ext) {
      const [axis, off, u0, u1, v0, v1] = ext.split(",");
      state.sliceExtent = { axis, offset: +off, u0: +u0, u1: +u1, v0: +v0, v1: +v1 };
    }
    if (plt) {
      const [imgW, plotH, imgH] = plt.split(",").map(Number);
      state.slicePlot = { imgW, plotH, imgH };
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const img = document.getElementById("imgSlice");
    const old = img.dataset.url;
    img.src = url;
    img.dataset.url = url;
    if (old) URL.revokeObjectURL(old);
    document.getElementById("sliceTiming").textContent = `${resp.headers.get("X-Slice-Ms") || "?"} ms`;
  } catch (e) {
    if (e && e.name === "AbortError") return;
    document.getElementById("sliceTiming").textContent = (e && e.message) ? e.message : "Slice error";
  }
  finally { bar.classList.remove("busy"); }
}

function sliceEventToWorld(ev) {
  const img = document.getElementById("imgSlice");
  if (!state.sliceExtent || !state.slicePlot || !img.clientWidth || !img.clientHeight) return null;
  const rect = img.getBoundingClientRect();
  const relX = (ev.clientX - rect.left) / rect.width;
  const relY = (ev.clientY - rect.top) / rect.height;
  const plotFracH = state.slicePlot.plotH / Math.max(1, state.slicePlot.imgH);
  if (relX < 0 || relX > 1 || relY < 0 || relY > plotFracH) return null;
  const fx = relX;
  const fy = 1.0 - (relY / plotFracH);
  const e = state.sliceExtent;
  const u = e.u0 + fx * (e.u1 - e.u0);
  const v = e.v0 + fy * (e.v1 - e.v0);
  if (e.axis === "x") return { pt: [e.offset, u, v], sx: relX * 100, sy: relY * 100 };
  if (e.axis === "y") return { pt: [u, e.offset, v], sx: relX * 100, sy: relY * 100 };
  return { pt: [u, v, e.offset], sx: relX * 100, sy: relY * 100 };
}

document.getElementById("sliceViewport").addEventListener("click", async ev => {
  const hit = sliceEventToWorld(ev);
  if (!hit) return;
  const [x, y, z] = hit.pt;
  const svg = document.getElementById("sliceOverlay");
  const mode = document.getElementById("clickMode").value;
  switchTab("locate");
  if (mode === "locate") {
    svg.innerHTML = `<circle cx="${hit.sx}%" cy="${hit.sy}%" r="5" fill="none" stroke="#38bdf8" stroke-width="2"/><line x1="${hit.sx-2}%" y1="${hit.sy}%" x2="${hit.sx+2}%" y2="${hit.sy}%" stroke="#facc15" stroke-width="1.5"/>`;
    document.getElementById("locCoords").value = `${x.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}`;
    document.getElementById("lostCoordsInput").value = `${x.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}`;
    await runLocatePoint(x, y, z);
  } else {
    if (!state.rulerFirst) {
      state.rulerFirst = hit;
      svg.innerHTML = `<circle cx="${hit.sx}%" cy="${hit.sy}%" r="4" fill="#34d399"/>`;
      document.getElementById("sliceHud").textContent = `Point A: (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)}) — click Point B`;
    } else {
      const a = state.rulerFirst;
      state.rulerFirst = null;
      svg.innerHTML = `<line x1="${a.sx}%" y1="${a.sy}%" x2="${hit.sx}%" y2="${hit.sy}%" stroke="#facc15" stroke-width="2"/><circle cx="${a.sx}%" cy="${a.sy}%" r="3.5" fill="#34d399"/><circle cx="${hit.sx}%" cy="${hit.sy}%" r="3.5" fill="#f97316"/>`;
      document.getElementById("traceFrom").value = a.pt.map(v=>v.toFixed(3)).join(",");
      document.getElementById("traceTo").value = hit.pt.map(v=>v.toFixed(3)).join(",");
      await runTraceRay(a.pt, hit.pt);
    }
  }
});

async function runLocatePoint(x, y, z) {
  const q = new URLSearchParams({ ...commonParams(), x, y, z });
  const r = await apiFetch(`/api/locate?${q}`);
  const d = await r.json();
  const res = d.result || {};
  document.getElementById("sliceHud").textContent = `(${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)}) -> ${res.text || res.status || "n/a"} | mat=${res.material}`;
  const col = state.matColourMap[String(res.material)] || "#64748b";
  document.getElementById("hitBody").innerHTML = `
    <div class="row-top" style="margin-bottom:4px">
      <strong class="mono">${esc(res.text || res.status || "n/a")}</strong>
      <span class="status-pill">${esc(res.status || "point")}</span>
    </div>
    <div class="mono muted" style="font-size:10.5px;display:flex;align-items:center;gap:6px">
      <span class="mat-dot" style="background:${/^#[0-9a-fA-F]{3,8}$/.test(col) ? col : "#64748b"}"></span>
      <span>cell=${esc(res.cell ?? "-")} · mat=${esc(res.material ?? "-")} · u=${esc(res.universe ?? "-")} · rho=${esc(res.density ?? "-")}</span>
    </div>`;
  document.getElementById("locatePre").textContent = JSON.stringify(d, null, 2);
}

async function runTraceRay(a, b) {
  const q = new URLSearchParams({ ...commonParams(), from: a.join(","), to: b.join(",") });
  const r = await apiFetch(`/api/trace?${q}`);
  const d = await r.json();
  if (d.error) { document.getElementById("locatePre").textContent = d.error; return; }
  const segs = d.segments || [];
  document.getElementById("sliceHud").textContent = `Distance = ${d.length_cm.toFixed(3)} cm | ${segs.length} segments`;
  document.getElementById("traceCard").style.display = "flex";
  document.getElementById("traceTotal").textContent = `${d.length_cm.toFixed(2)} cm (${segs.length})`;
  const totalLen = Math.max(1e-6, d.length_cm);
  document.getElementById("traceBar").innerHTML = segs.map(s => {
    const pct = Math.max(1, (s.length / totalLen) * 100);
    const rawCol = state.matColourMap[String(s.label.material)] || "#475569";
    const col = /^#[0-9a-fA-F]{3,8}$/.test(rawCol) ? rawCol : "#475569";
    return `<div title="${esc(s.label.text)} (${s.length.toFixed(2)} cm)" style="width:${pct.toFixed(2)}%;background:${col};border-right:1px solid rgba(0,0,0,0.35)"></div>`;
  }).join("");
  document.getElementById("traceTable").innerHTML = segs.slice(0, 24).map(s => {
    const rawCol = state.matColourMap[String(s.label.material)] || "#475569";
    const col = /^#[0-9a-fA-F]{3,8}$/.test(rawCol) ? rawCol : "#475569";
    return `<div class="seg-row">
      <div class="row-top">
        <span style="display:inline-flex;align-items:center;gap:5px"><span class="mat-dot" style="background:${col}"></span><strong>${esc(s.label.text)}</strong></span>
        <span class="mono">${s.length.toFixed(3)} cm</span>
      </div>
      <div class="mono muted" style="font-size:10px">t=[${s.t0.toFixed(2)}, ${s.t1.toFixed(2)}] · mat ${esc(s.label.material ?? "-")}</div>
    </div>`;
  }).join("");
  const lines = [`Ray distance: ${d.length_cm.toFixed(4)} cm (${segs.length} segments)\n`];
  for (const s of segs) lines.push(`t=[${s.t0.toFixed(3)}, ${s.t1.toFixed(3)}] len=${s.length.toFixed(3)} | mat=${s.label.material} | ${s.label.text}`);
  document.getElementById("locatePre").textContent = lines.join("\n");
}

const vp = document.getElementById("viewport3d");
vp.addEventListener("pointerdown", e => {
  if (e.target.closest(".float-pill")) return;
  state.dragging = true; state.lastX = e.clientX; state.lastY = e.clientY;
  vp.setPointerCapture(e.pointerId);
});
vp.addEventListener("pointermove", e => {
  if (!state.dragging) return;
  const dx = e.clientX - state.lastX, dy = e.clientY - state.lastY;
  if (dx === 0 && dy === 0) return;
  state.lastX = e.clientX; state.lastY = e.clientY;
  state.az -= dx * 0.6;
  state.el = Math.max(-85, Math.min(85, state.el + dy * 0.5));
  if (!state.rafPending) {
    state.rafPending = true;
    requestAnimationFrame(() => { state.rafPending = false; requestRender("340x340"); });
  }
  clearTimeout(hiResTimer);
  hiResTimer = setTimeout(() => requestRender("760x760"), 160);
});
vp.addEventListener("pointerup", () => { if (state.dragging) { state.dragging = false; requestRender("760x760"); } });
vp.addEventListener("wheel", e => {
  e.preventDefault();
  state.zoom = Math.max(0.3, Math.min(4.5, state.zoom * (e.deltaY < 0 ? 1.15 : 0.87)));
  requestRender("380x380");
  clearTimeout(hiResTimer);
  hiResTimer = setTimeout(() => requestRender("760x760"), 180);
}, { passive: false });

document.querySelectorAll(".float-pill button[data-preset]").forEach(btn => {
  btn.addEventListener("click", () => {
    const p = btn.dataset.preset;
    if (p === "iso") { state.az = -40; state.el = 24; }
    else if (p === "front") { state.az = 0; state.el = 0; }
    else if (p === "side") { state.az = 90; state.el = 0; }
    else if (p === "top") { state.az = -90; state.el = 84; }
    requestRender("760x760");
  });
});

document.querySelectorAll("#colourPills button").forEach(b => b.addEventListener("click", () => {
  document.getElementById("colourSelect").value = b.dataset.colour;
  requestRender("760x760"); requestSlice("560x560");
}));
document.querySelectorAll("#cutPills button").forEach(b => b.addEventListener("click", () => {
  document.getElementById("cutSelect").value = b.dataset.cut;
  requestRender("760x760");
}));
document.querySelectorAll("#axisSeg button").forEach(b => b.addEventListener("click", () => {
  document.getElementById("sliceAxis").value = b.dataset.axis;
  updateSliceBounds(); requestSlice("560x560");
}));

function bindQuickToggle(btnId, chkId) {
  document.getElementById(btnId).addEventListener("click", () => {
    const c = document.getElementById(chkId);
    c.checked = !c.checked;
    requestRender("760x760");
  });
}
bindQuickToggle("quickOutline", "chkOutline");
bindQuickToggle("quickAo", "chkAo");
bindQuickToggle("quickOrtho", "chkOrtho");
bindQuickToggle("quickVoid", "chkVoid");

document.getElementById("modelSelect").addEventListener("change", e => { state.model = e.target.value; loadModelInfo(); });
document.getElementById("btnLoadCustom").addEventListener("click", () => {
  const v = document.getElementById("customModelInput").value.trim();
  if (v) { state.model = v; loadModelInfo(); }
});
document.getElementById("colourSelect").addEventListener("change", () => { requestRender("760x760"); requestSlice("560x560"); });
document.getElementById("cutSelect").addEventListener("change", () => requestRender("760x760"));
document.getElementById("outlineSelect").addEventListener("change", () => requestSlice("560x560"));
document.getElementById("btnApplyRules").addEventListener("click", () => { loadModelInfo(); });
document.getElementById("btnClearFilters").addEventListener("click", () => {
  ["hideMatInput", "hideRuleInput", "isolateInput", "ghostInput", "universeInput", "levelInput", "cutBoxInput"].forEach(id => {
    document.getElementById(id).value = "";
  });
  document.getElementById("chkOrtho").checked = false;
  document.getElementById("chkVoid").checked = false;
  document.getElementById("chkGpu").checked = false;
  document.getElementById("chkOutline").checked = true;
  document.getElementById("chkAo").checked = true;
  loadModelInfo();
});
document.getElementById("btnResetCam").addEventListener("click", () => { state.az = -40; state.el = 24; state.zoom = 1.0; requestRender("760x760"); });
document.getElementById("sliceAxis").addEventListener("change", () => { updateSliceBounds(); requestSlice("560x560"); });
document.getElementById("sliceSlider").addEventListener("input", e => { document.getElementById("sliceOffsetLbl").textContent = parseFloat(e.target.value).toFixed(2); requestSlice("320x320"); });
document.getElementById("sliceSlider").addEventListener("change", () => requestSlice("560x560"));
["chkOutline", "chkAo", "chkOrtho", "chkVoid", "chkGpu"].forEach(id => {
  document.getElementById(id).addEventListener("change", () => requestRender("760x760"));
});

document.getElementById("btnLocate").addEventListener("click", () => {
  const parts = document.getElementById("locCoords").value.split(/[\s,]+/).filter(Boolean).map(Number);
  if (parts.length === 3) runLocatePoint(parts[0], parts[1], parts[2]);
});
document.getElementById("btnTrace").addEventListener("click", () => {
  const a = document.getElementById("traceFrom").value.split(/[\s,]+/).filter(Boolean).map(Number);
  const b = document.getElementById("traceTo").value.split(/[\s,]+/).filter(Boolean).map(Number);
  if (a.length === 3 && b.length === 3) runTraceRay(a, b);
});

async function runQaCheck() {
  switchTab("volumes");
  const badge = document.getElementById("qaBadge");
  badge.className = "status-pill";
  badge.textContent = "Checking...";
  document.getElementById("qaSummary").textContent = "Running parallel analytical ray sweep...";
  document.getElementById("volPre").textContent = "Running geometry QA check...";
  const q = new URLSearchParams({ ...commonParams(), h: document.getElementById("volH").value.trim() });
  const r = await apiFetch(`/api/check?${q}`);
  const d = await r.json();
  const ok = d.exit_code === 0;
  badge.className = "status-pill " + (ok ? "pass" : "fail");
  badge.textContent = ok ? "PASS" : "DEFECTS";
  document.getElementById("qaSummary").textContent = ok
    ? `Clean geometry at grid pitch h = ${Number(d.h || 0).toFixed(2)} cm (0 gaps, 0 overlaps).`
    : `${(d.problems || []).length} geometry defect group(s) detected.`;
  document.getElementById("volPre").textContent = (ok ? "PASS (0 gaps / 0 overlaps)\n" : "DEFECTS FOUND\n") + (d.output || JSON.stringify(d, null, 2));
}
document.getElementById("btnQaCheck").addEventListener("click", runQaCheck);
document.getElementById("btnCheckQaTab").addEventListener("click", runQaCheck);

document.getElementById("btnVolumes").addEventListener("click", async () => {
  document.getElementById("volPre").textContent = "Tracing volume lines...";
  const vParams = {
    ...commonParams(),
    by: document.getElementById("volBy").value,
    h: document.getElementById("volH").value.trim(),
    mass: document.getElementById("chkVolMass").checked ? "1" : "0",
  };
  const relSig = document.getElementById("volRelSigma").value.trim();
  if (relSig) vParams.rel_sigma = relSig;
  const q = new URLSearchParams(vParams);
  const r = await apiFetch(`/api/volume?${q}`);
  const d = await r.json();
  if (d.error) { document.getElementById("volPre").textContent = d.error; return; }
  const groups = d.groups || [];
  const maxVol = Math.max(1e-12, ...groups.map(g => Number(g.volume) || 0));
  document.getElementById("volChartCard").style.display = "flex";
  document.getElementById("volStepLbl").textContent = `h=${d.h.toFixed(2)} cm`;
  document.getElementById("volChart").innerHTML = groups.map(g => {
    const pct = Math.max(1, ((Number(g.volume) || 0) / maxVol) * 100);
    const rawCol = state.matColourMap[String(g.material ?? g.name)] || "var(--accent)";
    const col = (/^#[0-9a-fA-F]{3,8}$/.test(rawCol) || rawCol === "var(--accent)") ? rawCol : "var(--accent)";
    const massG = g.mass_g ?? g.mass;
    const massTxt = massG != null ? ` &middot; ${Number(massG).toExponential(3)} g` : "";
    return `<div class="vol-row">
      <div class="row-top">
        <strong>${esc(g.name)}</strong>
        <span class="mono">${Number(g.volume).toExponential(3)} &plusmn; ${Number(g.sigma).toExponential(1)} cm&sup3;${massTxt}</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${col}"></div></div>
    </div>`;
  }).join("");
  const lines = [`Volumes by ${d.by} (h = ${d.h.toFixed(3)} cm):\n`];
  for (const g of groups) {
    const massG = g.mass_g ?? g.mass;
    const massStr = massG != null ? `  mass=${Number(massG).toExponential(4)} g` : "";
    lines.push(`${g.name.padEnd(14)}  vol=${g.volume.toExponential(4)} +/- ${g.sigma.toExponential(2)} cm3${massStr} (${g.status})`);
  }
  document.getElementById("volPre").textContent = lines.join("\n");
});

document.getElementById("btnFingerprint").addEventListener("click", async () => {
  const q = new URLSearchParams(commonParams());
  const r = await apiFetch(`/api/fingerprint?${q}`);
  document.getElementById("fpPre").textContent = JSON.stringify(await r.json(), null, 2);
});
document.getElementById("btnDiff").addEventListener("click", async () => {
  const q = new URLSearchParams({ ...commonParams(), compare: document.getElementById("diffCompareInput").value.trim() });
  const r = await apiFetch(`/api/fingerprint?${q}`);
  document.getElementById("fpPre").textContent = JSON.stringify(await r.json(), null, 2);
});
document.getElementById("btnBbox").addEventListener("click", async () => {
  const q = new URLSearchParams({ ...commonParams(), cells: document.getElementById("bboxRuleInput").value.trim() });
  const r = await apiFetch(`/api/bbox?${q}`);
  document.getElementById("fpPre").textContent = JSON.stringify(await r.json(), null, 2);
});

document.getElementById("btnDemoField").addEventListener("click", async () => {
  const q = new URLSearchParams({ model: state.model, universe: document.getElementById("universeInput").value.trim() });
  const r = await apiFetch(`/api/demo_field?${q}`);
  const d = await r.json();
  if (d.field_path) {
    document.getElementById("fieldPathInput").value = d.field_path;
    document.getElementById("fieldPre").textContent = `Generated ${d.name} across ${d.cells} cells: ${d.field_path}`;
    requestRender("760x760");
    requestSlice("560x560");
  } else {
    document.getElementById("fieldPre").textContent = JSON.stringify(d, null, 2);
  }
});
document.getElementById("btnInspectTallies").addEventListener("click", async () => {
  const fpath = document.getElementById("fieldPathInput").value.trim();
  if (!fpath) {
    document.getElementById("fieldPre").textContent = "Enter an OpenMC .h5 path first.";
    return;
  }
  const r = await apiFetch(`/api/tallies?path=${encodeURIComponent(fpath)}`);
  const d = await r.json();
  document.getElementById("fieldPre").textContent = JSON.stringify(d, null, 2);
  if (d.tallies && d.tallies.length && !document.getElementById("tallyInput").value.trim()) {
    const t0 = d.tallies[0];
    if (t0.id != null) document.getElementById("tallyInput").value = String(t0.id);
    if (t0.scores && t0.scores.length && !document.getElementById("tallyScoreInput").value.trim()) {
      document.getElementById("tallyScoreInput").value = String(t0.scores[0]);
    }
  }
});
document.getElementById("btnApplyField").addEventListener("click", () => { requestRender("760x760"); requestSlice("560x560"); });
document.getElementById("btnClearField").addEventListener("click", () => {
  document.getElementById("fieldPathInput").value = "";
  ["tallyInput", "tallyScoreInput", "tallyNuclideInput", "tallyEnergyInput", "tallyParticleInput"].forEach(id => {
    document.getElementById(id).value = "";
  });
  document.getElementById("chkFieldError").checked = false;
  requestRender("760x760");
  requestSlice("560x560");
});

document.getElementById("btnDiagnoseLost").addEventListener("click", async () => {
  const radius = document.getElementById("lostRadiusInput").value.trim() || "1.0";
  const multiRaw = document.getElementById("lostPointsInput").value.trim();
  let q;
  if (multiRaw) {
    q = new URLSearchParams({ ...commonParams(), points: multiRaw, radius });
  } else {
    const parts = document.getElementById("lostCoordsInput").value.split(/[\s,]+/).filter(Boolean).map(Number);
    if (parts.length !== 3 || parts.some(Number.isNaN)) {
      document.getElementById("lostPre").textContent = "Enter three coordinates: x, y, z";
      return;
    }
    q = new URLSearchParams({ ...commonParams(), x: parts[0], y: parts[1], z: parts[2], radius });
  }
  const r = await apiFetch(`/api/lost?${q}`);
  const d = await r.json();
  document.getElementById("lostPre").textContent = JSON.stringify(d, null, 2);
});
document.getElementById("btnConvertMcnp").addEventListener("click", async () => {
  document.getElementById("lostPre").textContent = "Translating model to canonical MCNP deck...";
  const q = new URLSearchParams({ model: state.model });
  const r = await apiFetch(`/api/convert?${q}`);
  const d = await r.json();
  if (d.error) { document.getElementById("lostPre").textContent = d.error; return; }
  state.mcnpExportText = d.mcnp || "";
  document.getElementById("lostPre").textContent = state.mcnpExportText;
  const show = state.mcnpExportText ? "inline-flex" : "none";
  document.getElementById("btnDownloadMcnp").style.display = show;
  document.getElementById("btnCopyMcnp").style.display = show;
});
document.getElementById("btnCopyMcnp").addEventListener("click", () => {
  if (state.mcnpExportText && navigator.clipboard) navigator.clipboard.writeText(state.mcnpExportText);
});
document.getElementById("btnDownloadMcnp").addEventListener("click", () => {
  if (!state.mcnpExportText) return;
  const blob = new Blob([state.mcnpExportText], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${state.model}.mcnp.i`;
  a.click();
  URL.revokeObjectURL(a.href);
});

fetchModels().then(loadModelInfo);

const showcaseModal = document.getElementById("showcaseModal");
const showcaseVideo = document.getElementById("showcaseVideo");
const keysModal = document.getElementById("keysModal");
document.getElementById("btnShowcase").addEventListener("click", () => {
  showcaseModal.style.display = "flex";
  showcaseVideo.currentTime = 0;
  showcaseVideo.play().catch(() => {});
});
document.getElementById("btnCloseShowcase").addEventListener("click", () => {
  showcaseVideo.pause();
  showcaseModal.style.display = "none";
});
showcaseModal.addEventListener("click", ev => {
  if (ev.target === showcaseModal) { showcaseVideo.pause(); showcaseModal.style.display = "none"; }
});
document.getElementById("btnKeys").addEventListener("click", () => { keysModal.style.display = "flex"; });
document.getElementById("btnCloseKeys").addEventListener("click", () => { keysModal.style.display = "none"; });
keysModal.addEventListener("click", ev => { if (ev.target === keysModal) keysModal.style.display = "none"; });
document.addEventListener("keydown", ev => {
  if (ev.target && ["INPUT", "TEXTAREA", "SELECT"].includes(ev.target.tagName)) return;
  if (ev.key === "Escape") {
    showcaseVideo.pause(); showcaseModal.style.display = "none"; keysModal.style.display = "none";
  } else if (ev.key === "r" || ev.key === "R") {
    document.getElementById("btnResetCam").click();
  } else if (ev.key === "f" || ev.key === "F") {
    toggleFilters();
  } else if (ev.key === "t" || ev.key === "T") {
    const idx = (THEMES.indexOf(document.documentElement.dataset.theme) + 1) % THEMES.length;
    applyTheme(THEMES[idx]);
  } else if (ev.key === "q" || ev.key === "Q") {
    runQaCheck();
  } else if (ev.key === "?") {
    keysModal.style.display = keysModal.style.display === "flex" ? "none" : "flex";
  } else if (["1","2","3","4","5"].includes(ev.key)) {
    const cuts = ["y_neg", "wedge90", "x_neg", "z_pos", "none"];
    document.getElementById("cutSelect").value = cuts[Number(ev.key) - 1];
    requestRender("760x760");
  }
});
