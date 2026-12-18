(() => {
  const $ = (id) => document.getElementById(id);
  const state = { mode: "classification", features: {}, sample: null, ready: false };
  const names = { RSI: "RSI", MACD: "MACD", Close_df: "Closing price", Volume: "Volume", Open: "Opening price", High: "Day high", Low: "Day low" };
  const groups = [["PRICE & VOLUME", /close|open|high|low|volume|price|adj/i], ["MOMENTUM & TREND", /rsi|macd|momentum|roc|cci|stoch|williams|adx|trend/i], ["MARKET CONTEXT", /.*/]];

  function labelFor(name) { return names[name] || name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()); }
  function escapeHTML(value) { return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]); }
  function setConnection(online, text) {
    $("connection-pill").classList.toggle("online", online);
    $("connection-pill").classList.toggle("offline", !online);
    $("connection-label").textContent = text;
    $("service-state").textContent = online ? "READY" : "OFFLINE";
    $("service-state").closest(".live-indicator").classList.toggle("online", online);
    $("service-state").closest(".live-indicator").classList.toggle("offline", !online);
  }
  function currentFeatures() { return state.features[state.mode] || []; }
  function randomExampleValue(field, reference) {
    const base = Number(reference);
    const randomBetween = (min, max) => min + Math.random() * (max - min);
    const key = field.toLowerCase();
    let value;
    if (key.includes("rsi")) value = randomBetween(25, 75);
    else if (key.includes("return")) value = randomBetween(-2.5, 2.5);
    else if (key.includes("vix")) value = randomBetween(10, 35);
    else if (key.includes("volatility")) value = randomBetween(0.2, 3);
    else if (key.includes("volume")) value = base * randomBetween(0.65, 1.35);
    else if (key.includes("high_low")) value = Math.abs(base) * randomBetween(0.55, 1.45);
    else if (/close|open|high|low|price|ma_|lag/.test(key)) value = base * randomBetween(0.97, 1.03);
    else if (key.includes("macd")) value = base + randomBetween(-Math.max(Math.abs(base) * 0.6, 5), Math.max(Math.abs(base) * 0.6, 5));
    else value = base + randomBetween(-Math.max(Math.abs(base) * 0.2, 1), Math.max(Math.abs(base) * 0.2, 1));

    const decimals = /volume/i.test(field) ? 0 : /close|open|high|low|price|ma_|lag/i.test(key) ? 2 : 4;
    return Number(value.toFixed(decimals));
  }
  function renderFields() {
    const fields = currentFeatures();
    const host = $("feature-fields");
    if (!fields.length) { host.innerHTML = '<div class="loading-fields">Model feature metadata is unavailable.</div>'; return; }
    host.innerHTML = "";
    const assigned = new Set();
    for (const [title, pattern] of groups) {
      const section = fields.filter((field) => !assigned.has(field) && pattern.test(field));
      if (!section.length) continue;
      section.forEach((field) => assigned.add(field));
      const heading = document.createElement("div");
      heading.className = "feature-group-label";
      heading.textContent = title;
      host.append(heading);
      for (const field of section) {
        const wrapper = document.createElement("div");
        wrapper.className = "feature-field";
        const inputId = `feature-${field.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
        wrapper.innerHTML = `<label for="${escapeHTML(inputId)}">${escapeHTML(labelFor(field))}<span class="feature-unit">${escapeHTML(field)}</span></label><input id="${escapeHTML(inputId)}" name="${escapeHTML(field)}" type="number" step="any" required placeholder="Enter value" autocomplete="off" />`;
        host.append(wrapper);
      }
    }
    // Keep any feature names that did not match a grouping rule visible.
    for (const field of fields.filter((name) => !assigned.has(name))) {
      const wrapper = document.createElement("div"); wrapper.className = "feature-field";
      wrapper.innerHTML = `<label>${escapeHTML(labelFor(field))}<span class="feature-unit">${escapeHTML(field)}</span></label><input name="${escapeHTML(field)}" type="number" step="any" required placeholder="Enter value" />`;
      host.append(wrapper);
    }
    if (state.sample) {
      const button = document.createElement("button"); button.type = "button"; button.className = "sample-button";
      button.textContent = "Fill example";
      button.addEventListener("click", () => {
        const values = state.sample[state.mode] || {};
        host.querySelectorAll("input[name]").forEach((input) => {
          const reference = values[input.name];
          if (reference != null && Number.isFinite(Number(reference))) input.value = randomExampleValue(input.name, reference);
        });
        clearError();
      });
      host.append(button);
    }
    $("feature-count-tag").textContent = `${fields.length} FEATURES`;
    $("submit-button").disabled = !state.ready;
  }
  function renderOptions() {
    $("form-options").innerHTML = state.mode === "classification"
      ? '<label class="option-label">Minimum confidence <select name="confidence_threshold"><option value="">No threshold</option><option value="0.5">50%</option><option value="0.6">60%</option><option value="0.7">70%</option><option value="0.8">80%</option></select></label><label class="option-label checkbox-option"><input name="return_probabilities" type="checkbox" checked /> Show class probabilities</label>'
      : '<label class="option-label">Range confidence <select name="confidence_level"><option value="0.9">90%</option><option value="0.95" selected>95%</option><option value="0.99">99%</option></select></label><label class="option-label checkbox-option"><input name="return_interval" type="checkbox" checked /> Show prediction range</label>';
    $("submit-label").textContent = state.mode === "classification" ? "Generate signal" : "Estimate price";
    $("form-description").textContent = state.mode === "classification" ? "Estimate the next trading signal from technical and market indicators." : "Estimate the next closing price from the selected market features.";
  }
  function chooseMode(mode) {
    state.mode = mode;
    for (const button of document.querySelectorAll(".mode-button")) {
      const active = button.dataset.mode === mode;
      button.classList.toggle("active", active); button.setAttribute("aria-selected", String(active));
    }
    renderFields(); renderOptions(); clearError();
  }
  function clearError() { $("form-error").hidden = true; $("form-error").textContent = ""; }
  function showError(message) { $("form-error").textContent = message; $("form-error").hidden = false; }
  const wait = (milliseconds) => new Promise((resolve) => window.setTimeout(resolve, milliseconds));
  async function fetchJSON(path) {
    let lastError;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      try {
        const response = await fetch(path, { cache: "no-store" });
        if (!response.ok) {
          lastError = new Error(`${path} returned HTTP ${response.status}`);
          if (response.status < 500 && response.status !== 408 && response.status !== 429) break;
        } else {
          try { return await response.json(); }
          catch { lastError = new Error(`${path} returned invalid JSON`); break; }
        }
      } catch (error) {
        lastError = new Error(`${path} could not be reached (${error.message || "network error"})`);
      }
      if (attempt < 2) await wait(500 * (attempt + 1));
    }
    throw lastError || new Error(`${path} could not be loaded`);
  }
  function renderLoadError(error) {
    const host = $("feature-fields");
    host.innerHTML = `<div class="loading-fields">${escapeHTML(error.message)}. Check your connection, then retry.</div>`;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sample-button";
    button.textContent = "Retry connection";
    button.addEventListener("click", load);
    host.append(button);
  }
  function percent(number) { return `${(number * 100).toFixed(1)}%`; }
  function money(number) { return new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 2 }).format(number); }
  function resultBase(response) {
    const drift = response.drift_detected ? '<span class="drift-chip warning"><i></i> INPUT DRIFT</span>' : '<span class="drift-chip"><i></i> INPUT IN RANGE</span>';
    return `<div class="result-status-row"><span class="result-model-chip">${escapeHTML(response.model_version)}</span>${drift}</div>`;
  }
  function renderClassification(data) {
    const signal = data.predicted_class.toLowerCase();
    let html = `${resultBase(data)}<div class="result-main"><div class="result-label">PREDICTED NEXT SIGNAL</div><div class="signal-result"><span class="signal-word ${signal}">${escapeHTML(data.predicted_class)}</span><span class="confidence-copy">${percent(data.confidence)} confidence</span></div><p class="result-subline">${data.confidence_flag ? "Prediction meets your confidence preference." : "Prediction is below your selected confidence preference."}</p><div class="confidence-track"><span style="width:${Math.max(0, Math.min(100, data.confidence * 100))}%"></span></div></div>`;
    if (data.probabilities) {
      html += '<div class="probability-title"><span>CLASS PROBABILITIES</span><span>MODEL OUTPUT</span></div>';
      for (const [name, value] of Object.entries(data.probabilities)) html += `<div class="probability-row"><span>${escapeHTML(name)}</span><span class="probability-bar"><i style="width:${Math.max(0, Math.min(100, value * 100))}%"></i></span><strong>${percent(value)}</strong></div>`;
    }
    if (!data.probabilities_calibrated) html += '<div class="calibration-note">The saved probability calibrator is unavailable or degenerate. Probabilities use the base model and should not be read as calibrated confidence.</div>';
    return html + `<div class="result-foot"><span>DRIFT SCORE ${data.drift_score == null ? "—" : Number(data.drift_score).toFixed(2)}</span><span>${data.probabilities_calibrated ? "CALIBRATED PROBABILITIES" : "BASE MODEL PROBABILITIES"}</span></div>`;
  }
  function renderRegression(data) {
    let html = `${resultBase(data)}<div class="price-result"><div class="result-label">ESTIMATED NEXT CLOSING PRICE</div><div class="price-value">${money(data.predicted_price)}</div><p class="price-description">Model estimate in Indian rupees</p>`;
    if (data.prediction_interval) {
      const { lower, upper } = data.prediction_interval;
      html += `<div class="interval-block"><div class="interval-head"><span>PREDICTION RANGE</span><b>${percent(data.confidence_level)} confidence</b></div><div class="interval-visual"><span class="interval-line"></span><span class="interval-range"></span><span class="interval-marker"></span></div><div class="interval-labels"><span>${money(lower)}</span><span>ESTIMATE</span><span>${money(upper)}</span></div></div>`;
    }
    html += `</div><div class="result-foot"><span>DRIFT SCORE ${data.drift_score == null ? "—" : Number(data.drift_score).toFixed(2)}</span><span>${data.confidence_flag ? "RELIABILITY CHECK PASSED" : "RELIABILITY CHECK FLAGGED"}</span></div>`;
    return html;
  }
  async function load() {
    $("today-date").textContent = new Intl.DateTimeFormat("en", { dateStyle: "medium" }).format(new Date()).toUpperCase();
    try {
      const [health, features, info, sample] = await Promise.all(["/health", "/features", "/model/info", "/features/sample"].map(fetchJSON));
      state.features = features; state.sample = sample; state.ready = health.status === "healthy";
      setConnection(state.ready, state.ready ? "Models ready" : "Models unavailable");
      $("classification-count").textContent = features.classification.length; $("regression-count").textContent = features.regression.length;
      $("classification-model").textContent = info.classification?.model_type || info.classification?.model || "Signal classifier";
      $("regression-model").textContent = info.regression?.model_type || info.regression?.model || "Price regressor";
      const cMetrics = info.classification?.metrics || {}; const rMetrics = info.regression?.metrics || {};
      $("classification-metric").textContent = Object.entries(cMetrics).slice(0, 2).map(([key, value]) => `${key}: ${typeof value === "number" ? value.toFixed(3) : value}`).join(" · ") || "Three classes · HOLD / BUY / SELL";
      $("regression-metric").textContent = Object.entries(rMetrics).slice(0, 2).map(([key, value]) => `${key}: ${typeof value === "number" ? value.toFixed(3) : value}`).join(" · ") || "Next-day estimate · INR";
      renderOptions(); renderFields();
      if (!state.ready) {
        renderLoadError(new Error("The prediction service responded but its models are unavailable"));
        showError("The page loaded, but the prediction models are unavailable. Try again shortly.");
      }
    } catch (error) {
      setConnection(false, "Service offline");
      renderLoadError(error);
      showError(`Could not load the prediction service (${error.message}). Use Retry connection or check the network.`);
    }
  }
  document.querySelectorAll(".mode-button").forEach((button) => button.addEventListener("click", () => chooseMode(button.dataset.mode)));
  $("prediction-form").addEventListener("submit", async (event) => {
    event.preventDefault(); clearError();
    const form = new FormData(event.currentTarget); const features = {};
    for (const field of currentFeatures()) { const value = form.get(field); if (value === null || value.trim() === "" || !Number.isFinite(Number(value))) { showError(`Enter a valid number for ${labelFor(field)}.`); return; } features[field] = Number(value); }
    const classification = state.mode === "classification";
    const payload = classification
      ? { features, return_probabilities: form.has("return_probabilities"), ...(form.get("confidence_threshold") ? { confidence_threshold: Number(form.get("confidence_threshold")) } : {}) }
      : { features, return_interval: form.has("return_interval"), confidence_level: Number(form.get("confidence_level")) };
    const button = $("submit-button"); button.disabled = true; button.classList.add("loading"); $("submit-label").textContent = "Running model…";
    try {
      const response = await fetch(`/predict/${state.mode}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      const data = await response.json(); if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
      $("empty-result").hidden = true; $("result-content").hidden = false;
      $("result-content").innerHTML = classification ? renderClassification(data) : renderRegression(data);
      $("result-timestamp").textContent = `GENERATED ${new Intl.DateTimeFormat("en", { hour: "2-digit", minute: "2-digit" }).format(new Date()).toUpperCase()}`;
    } catch (error) { showError(error.message || "Prediction failed. Check the entered feature values and try again."); }
    finally { button.disabled = !state.ready; button.classList.remove("loading"); $("submit-label").textContent = classification ? "Generate signal" : "Estimate price"; }
  });
  load();
})();
