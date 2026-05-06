const state = {
  states: [],
  metrics: [],
  models: {},
  forecast: [],
};

const el = {
  healthStatus: document.querySelector("#healthStatus"),
  stateCount: document.querySelector("#stateCount"),
  topModel: document.querySelector("#topModel"),
  horizonText: document.querySelector("#horizonText"),
  stateSelect: document.querySelector("#stateSelect"),
  weeksInput: document.querySelector("#weeksInput"),
  forecastStateBtn: document.querySelector("#forecastStateBtn"),
  forecastAllBtn: document.querySelector("#forecastAllBtn"),
  message: document.querySelector("#message"),
  chart: document.querySelector("#chart"),
  chartTitle: document.querySelector("#chartTitle"),
  chartSubtitle: document.querySelector("#chartSubtitle"),
  modelBadge: document.querySelector("#modelBadge"),
  metricsBody: document.querySelector("#metricsBody"),
  forecastBody: document.querySelector("#forecastBody"),
  tableSearch: document.querySelector("#tableSearch"),
  downloadBtn: document.querySelector("#downloadBtn"),
  outputSubtitle: document.querySelector("#outputSubtitle"),
};

const currency = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 0,
});

function setBusy(isBusy, text) {
  el.forecastStateBtn.disabled = isBusy;
  el.forecastAllBtn.disabled = isBusy;
  el.message.classList.remove("error");
  el.message.textContent = text;
}

function setError(error) {
  el.forecastStateBtn.disabled = false;
  el.forecastAllBtn.disabled = false;
  el.message.classList.add("error");
  el.message.textContent = error.message || "Something went wrong.";
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `${response.status} ${response.statusText}`);
  }
  return response.json();
}

function selectedRows() {
  return state.metrics
    .filter((row) => row.selected)
    .sort((a, b) => a.state.localeCompare(b.state));
}

function renderStateOptions() {
  el.stateSelect.innerHTML = state.states
    .map((name) => `<option value="${name}">${name}</option>`)
    .join("");
  if (state.states.includes("California")) {
    el.stateSelect.value = "California";
  }
}

function renderSummary() {
  const counts = selectedRows().reduce((acc, row) => {
    acc[row.model] = (acc[row.model] || 0) + 1;
    return acc;
  }, {});
  const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  el.stateCount.textContent = String(state.states.length);
  el.topModel.textContent = top ? `${top[0]} (${top[1]})` : "--";
}

function renderMetrics() {
  const query = el.tableSearch.value.trim().toLowerCase();
  const rows = selectedRows().filter((row) => row.state.toLowerCase().includes(query));
  el.metricsBody.innerHTML = rows
    .map(
      (row) => `
        <tr>
          <td>${row.state}</td>
          <td><span class="model-pill">${row.model}</span></td>
          <td>${currency.format(row.rmse)}</td>
          <td>${currency.format(row.mae)}</td>
          <td>${row.mape == null ? "--" : `${row.mape.toFixed(2)}%`}</td>
        </tr>
      `,
    )
    .join("");
}

function renderForecastTable(rows) {
  el.forecastBody.innerHTML = rows
    .map(
      (row) => `
        <tr>
          <td>${row.state}</td>
          <td>${row.date}</td>
          <td>${currency.format(row.prediction)}</td>
          <td>${row.model}</td>
        </tr>
      `,
    )
    .join("");
}

function groupedForecast(rows) {
  return rows.reduce((acc, row) => {
    if (!acc[row.state]) acc[row.state] = [];
    acc[row.state].push(row);
    return acc;
  }, {});
}

function renderChart(rows, label) {
  if (!rows.length) {
    el.chart.innerHTML = '<div class="empty-chart">No forecast data yet.</div>';
    return;
  }

  const chartRows = rows.slice(0, 26);
  const values = chartRows.map((row) => row.prediction);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const width = 920;
  const height = 380;
  const pad = { top: 30, right: 28, bottom: 56, left: 76 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const xStep = chartRows.length > 1 ? innerW / (chartRows.length - 1) : innerW;

  const points = chartRows.map((row, index) => {
    const x = pad.left + index * xStep;
    const y = pad.top + innerH - ((row.prediction - min) / span) * innerH;
    return { ...row, x, y };
  });

  const path = points.map((point, index) => `${index === 0 ? "M" : "L"} ${point.x} ${point.y}`).join(" ");
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((ratio) => {
    const y = pad.top + innerH - ratio * innerH;
    const value = min + ratio * span;
    return { y, value };
  });

  el.chart.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${label} forecast line chart">
      ${ticks
        .map(
          (tick) => `
          <line x1="${pad.left}" x2="${width - pad.right}" y1="${tick.y}" y2="${tick.y}" stroke="#e4eaf0" />
          <text x="${pad.left - 10}" y="${tick.y + 4}" text-anchor="end" class="axis-label">${currency.format(tick.value)}</text>
        `,
        )
        .join("")}
      <path d="${path}" class="line" />
      ${points
        .map(
          (point, index) => `
          <circle class="dot" cx="${point.x}" cy="${point.y}" r="5">
            <title>${point.state} ${point.date}: ${currency.format(point.prediction)}</title>
          </circle>
          <text x="${point.x}" y="${height - 24}" text-anchor="middle" class="axis-label">${index + 1}</text>
        `,
        )
        .join("")}
      <text x="${pad.left}" y="${height - 8}" class="axis-label">Forecast week number</text>
    </svg>
  `;
}

function renderAllStatesChart(rows) {
  const groups = groupedForecast(rows);
  const totals = Object.values(groups).flatMap((items) => items);
  const byDate = totals.reduce((acc, row) => {
    acc[row.date] = (acc[row.date] || 0) + row.prediction;
    return acc;
  }, {});
  const aggregate = Object.entries(byDate).map(([date, prediction]) => ({
    state: "All States",
    date,
    prediction,
    model: "selected models",
  }));
  renderChart(aggregate, "All states");
}

function updateForecastView(rows, mode) {
  state.forecast = rows;
  renderForecastTable(rows);
  el.outputSubtitle.textContent = `${rows.length} forecast rows returned by the API.`;

  if (mode === "all") {
    el.chartTitle.textContent = "All States Forecast";
    el.chartSubtitle.textContent = "Aggregated sales prediction across all state-level selected models.";
    el.modelBadge.textContent = "per-state best models";
    renderAllStatesChart(rows);
    return;
  }

  const stateName = rows[0]?.state || el.stateSelect.value;
  const modelName = rows[0]?.model || "--";
  el.chartTitle.textContent = `${stateName} Forecast`;
  el.chartSubtitle.textContent = "Next weeks predicted sales from the selected model.";
  el.modelBadge.textContent = modelName;
  renderChart(rows, stateName);
}

async function forecastState() {
  const weeks = Number(el.weeksInput.value || 8);
  const stateName = el.stateSelect.value;
  el.horizonText.textContent = `${weeks} weeks`;
  setBusy(true, `Forecasting ${stateName}.`);
  try {
    const data = await fetchJson(`/forecast/${encodeURIComponent(stateName)}?weeks=${weeks}`);
    updateForecastView(data.forecasts, "state");
    setBusy(false, `Loaded ${stateName} forecast.`);
  } catch (error) {
    setError(error);
  }
}

async function forecastAll() {
  const weeks = Number(el.weeksInput.value || 8);
  el.horizonText.textContent = `${weeks} weeks`;
  setBusy(true, "Forecasting all states. First run can take a moment while models warm up.");
  try {
    const data = await fetchJson(`/forecast?weeks=${weeks}`);
    updateForecastView(data.forecasts, "all");
    setBusy(false, `Loaded ${data.forecasts.length} forecast rows for all states.`);
  } catch (error) {
    setError(error);
  }
}

function downloadCsv() {
  if (!state.forecast.length) return;
  const header = ["state", "date", "prediction", "model"];
  const lines = state.forecast.map((row) =>
    header.map((key) => `"${String(row[key]).replaceAll('"', '""')}"`).join(","),
  );
  const blob = new Blob([[header.join(","), ...lines].join("\n")], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "sales_forecast.csv";
  link.click();
  URL.revokeObjectURL(url);
}

async function boot() {
  setBusy(true, "Loading API data.");
  try {
    const [health, states, models, metrics] = await Promise.all([
      fetchJson("/health"),
      fetchJson("/states"),
      fetchJson("/models"),
      fetchJson("/metrics"),
    ]);
    el.healthStatus.textContent = health.status === "ok" ? "Online" : "Check";
    state.states = states;
    state.models = models;
    state.metrics = metrics;
    renderStateOptions();
    renderSummary();
    renderMetrics();
    setBusy(false, "Ready. Choose a state or forecast all states.");
    await forecastState();
  } catch (error) {
    el.healthStatus.textContent = "Offline";
    setError(error);
  }
}

el.forecastStateBtn.addEventListener("click", forecastState);
el.forecastAllBtn.addEventListener("click", forecastAll);
el.tableSearch.addEventListener("input", renderMetrics);
el.downloadBtn.addEventListener("click", downloadCsv);
el.weeksInput.addEventListener("change", () => {
  const value = Math.max(1, Math.min(26, Number(el.weeksInput.value || 8)));
  el.weeksInput.value = String(value);
  el.horizonText.textContent = `${value} weeks`;
});

boot();
