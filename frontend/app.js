/* Offline Drive console. Renders only what the backend actually reports.
   Fixtures come from scripts/export_frontend_fixtures.py; swapping that for a
   live bridge is the only change needed to drive this from the running system. */
(() => {
'use strict';

/* ---------- inline icons: no icon font, nothing fetched ---------- */
const P = d => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
  stroke-linecap="round" stroke-linejoin="round">${d}</svg>`;
const ICON = {
  drive:  P('<path d="M3 11l18-8-8 18-2-8-8-2z"/>'),
  route:  P('<circle cx="6" cy="19" r="2.5"/><circle cx="18" cy="5" r="2.5"/><path d="M6 16.5V9a4 4 0 014-4h4"/>'),
  trips:  P('<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/><path d="M12 7v5l3 2"/>'),
  maps:   P('<path d="M9 3L3 6v15l6-3 6 3 6-3V3l-6 3-6-3z"/><path d="M9 3v15M15 6v15"/>'),
  system: P('<path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>'),
  depart: P('<path d="M12 20V6"/><path d="M6 12l6-6 6 6"/>'),
  left:   P('<path d="M18 20v-7a4 4 0 00-4-4H7"/><path d="M11 5L6 9l5 4"/>'),
  right:  P('<path d="M6 20v-7a4 4 0 014-4h7"/><path d="M13 5l5 4-5 4"/>'),
  slight_left:  P('<path d="M16 20v-6a5 5 0 00-5-5H8"/><path d="M11 5L7.5 9 11 13"/>'),
  slight_right: P('<path d="M8 20v-6a5 5 0 015-5h3"/><path d="M13 5l3.5 4L13 13"/>'),
  uturn:  P('<path d="M7 20V10a4 4 0 118 0v4"/><path d="M11 18l4 4 4-4"/>'),
  continue: P('<path d="M12 20V5"/><path d="M7 10l5-5 5 5"/>'),
  arrive: P('<path d="M12 21s7-6.2 7-11a7 7 0 10-14 0c0 4.8 7 11 7 11z"/><circle cx="12" cy="10" r="2.5"/>')
};

const $ = id => document.getElementById(id);
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d);
const km = m => m >= 1000 ? (m / 1000).toFixed(m < 10000 ? 2 : 1) + ' km' : Math.round(m) + ' m';
const dur = s => { s = Math.max(0, Math.round(s)); const h = s / 3600 | 0, m = (s % 3600) / 60 | 0;
  return h ? `${h} h ${String(m).padStart(2, '0')} m` : `${m} m ${String(s % 60).padStart(2, '0')} s`; };
const bytes = b => b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : (b / 1e6).toFixed(0) + ' MB';

/* reliability state -> semantic class. The one mapping the whole UI leans on. */
const TONE = { RELIABLE: 'ok', DEGRADED: 'warn', UNRELIABLE: 'bad', INVALID: 'null' };
const FUSE = { GNSS: 'ok', FUSED: 'ok', DEAD_RECKONING: 'warn', DEGRADED: 'warn', UNAVAILABLE: 'bad' };
const NAVT = { ACTIVE: 'ok', ARRIVED: 'ok', IDLE: 'null', REROUTED: 'warn', OFF_ROUTE: 'warn',
  POSITION_UNCERTAIN: 'warn', MATCH_UNAVAILABLE: 'warn', ROUTE_END: 'warn',
  POSITION_UNAVAILABLE: 'bad', NO_ROUTE: 'bad', MAP_UNAVAILABLE: 'bad' };
const MIXC = { RELIABLE: 'var(--ok)', DEGRADED: 'var(--warn)', UNRELIABLE: 'var(--bad)', INVALID: 'var(--null)' };
const chip = (txt, tone, dot) =>
  `<span class="chip ${tone || 'null'}">${dot ? '<span class="dot"></span>' : ''}${txt}</span>`;

const D = {};
let tick = 0, timer = null, ROUTE_START = 0;

/* ---------- map: real polylines on canvas, drawn offline ---------- */
function drawMap(cv, poly, opts = {}) {
  if (!cv || !poly || poly.length < 2) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);

  const lat = poly.map(p => p[0]), lon = poly.map(p => p[1]);
  const la0 = Math.min(...lat), la1 = Math.max(...lat);
  const lo0 = Math.min(...lon), lo1 = Math.max(...lon);
  const kx = Math.cos((la0 + la1) / 2 * Math.PI / 180);
  const pad = 22;
  const sx = (lo1 - lo0) ? (w - pad * 2) / ((lo1 - lo0) * kx) : 1;
  const sy = (la1 - la0) ? (h - pad * 2) / (la1 - la0) : 1;
  const s = Math.min(sx, sy);
  const cxp = (w - (lo1 - lo0) * kx * s) / 2, cyp = (h - (la1 - la0) * s) / 2;
  const X = p => cxp + (p[1] - lo0) * kx * s;
  const Y = p => h - (cyp + (p[0] - la0) * s);

  // graticule
  g.strokeStyle = 'rgba(38,64,73,.55)'; g.lineWidth = 1;
  for (let i = 1; i < 5; i++) {
    g.beginPath(); g.moveTo(0, h * i / 5); g.lineTo(w, h * i / 5); g.stroke();
    g.beginPath(); g.moveTo(w * i / 5, 0); g.lineTo(w * i / 5, h); g.stroke();
  }
  // glow then line
  g.lineJoin = g.lineCap = 'round';
  g.strokeStyle = opts.glow || 'rgba(61,214,245,.18)'; g.lineWidth = 8;
  g.beginPath(); poly.forEach((p, i) => i ? g.lineTo(X(p), Y(p)) : g.moveTo(X(p), Y(p))); g.stroke();
  g.strokeStyle = opts.color || '#3DD6F5'; g.lineWidth = 2.2;
  g.beginPath(); poly.forEach((p, i) => i ? g.lineTo(X(p), Y(p)) : g.moveTo(X(p), Y(p))); g.stroke();

  // endpoints
  const mark = (p, fill, r) => { g.beginPath(); g.arc(X(p), Y(p), r, 0, 7); g.fillStyle = fill; g.fill(); };
  mark(poly[0], '#49D17E', 4.5);
  mark(poly[poly.length - 1], '#F2B134', 4.5);

  if (opts.cursor) {
    const c = opts.cursor;
    g.beginPath(); g.arc(X(c), Y(c), 13, 0, 7);
    g.fillStyle = 'rgba(61,214,245,.13)'; g.fill();
    if (opts.radiusPx) { g.beginPath(); g.arc(X(c), Y(c), opts.radiusPx, 0, 7);
      g.strokeStyle = 'rgba(61,214,245,.4)'; g.setLineDash([3, 3]); g.lineWidth = 1; g.stroke(); g.setLineDash([]); }
    mark(c, '#DCE8EC', 5);
  }
  // scale bar
  const metres = (lo1 - lo0) * kx * 111320;
  if (opts.scaleEl) opts.scaleEl.textContent = km(metres) + ' across';
}

/* ---------- sparkline of sigma ---------- */
function drawSpark(el, vals, cuts) {
  if (!el || !vals.length) return;
  const w = 340, h = 46, pad = 2;
  const max = Math.max(cuts.deg * 1.25, ...vals);
  const Y = v => h - pad - (v / max) * (h - pad * 2);
  // A single sample would divide by zero and emit NaN coordinates, which the
  // SVG parser rejects outright; hold it at the right edge instead.
  const span = Math.max(1, vals.length - 1);
  const X = i => (i / span) * w;
  const pts = vals.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
  el.setAttribute('viewBox', `0 0 ${w} ${h}`);
  el.innerHTML = `
    <rect x="0" y="${Y(cuts.rel).toFixed(1)}" width="${w}" height="${(h - Y(cuts.rel)).toFixed(1)}"
      fill="rgba(73,209,126,.10)"/>
    <rect x="0" y="${Y(cuts.deg).toFixed(1)}" width="${w}" height="${(Y(cuts.rel) - Y(cuts.deg)).toFixed(1)}"
      fill="rgba(242,177,52,.10)"/>
    <line x1="0" y1="${Y(cuts.rel).toFixed(1)}" x2="${w}" y2="${Y(cuts.rel).toFixed(1)}"
      stroke="var(--ok)" stroke-width="1" stroke-dasharray="3 3" opacity=".7"/>
    <line x1="0" y1="${Y(cuts.deg).toFixed(1)}" x2="${w}" y2="${Y(cuts.deg).toFixed(1)}"
      stroke="var(--warn)" stroke-width="1" stroke-dasharray="3 3" opacity=".7"/>
    <polyline points="${pts}" fill="none" stroke="var(--cy)" stroke-width="1.6"
      stroke-linejoin="round" stroke-linecap="round"/>
    <circle cx="${X(vals.length - 1).toFixed(1)}" cy="${Y(vals[vals.length - 1]).toFixed(1)}" r="2.6" fill="var(--cy)"/>`;
}

/* ---------- live drive ---------- */
function renderLive() {
  const S = D.live.samples, n = S.length;
  const i = tick % n, s = S[i];
  const cuts = { rel: D.gate.sigma_reliable, deg: D.gate.sigma_degraded };

  const kmh = s.speed_mps * 3.6;
  $('spdKmh').textContent = s.speed_mps == null ? '—' : Math.round(kmh);
  $('spdMs').textContent = fmt(s.speed_mps, 2) + ' m/s';
  const tone = TONE[s.state] || 'null';
  $('spdKmh').style.color = s.state === 'UNRELIABLE' ? 'var(--fg-2)' : 'var(--fg)';
  $('relChip').className = 'chip ' + tone;
  $('relChip').innerHTML = '<span class="dot"></span>' + s.state;

  // sigma band: mu with its ±1σ interval, scaled against the gate's own max
  const scale = Math.max(kmh + s.sigma * 3.6 * 1.6, 60);
  const pc = v => Math.max(0, Math.min(100, v / scale * 100));
  $('bandSig').style.left = pc(kmh - s.sigma * 3.6) + '%';
  $('bandSig').style.width = Math.max(1, pc(2 * s.sigma * 3.6)) + '%';
  $('bandMu').style.left = pc(kmh) + '%';
  $('bandMid').textContent = '1σ band ±' + fmt(s.sigma * 3.6, 1);
  $('bandMax').textContent = Math.round(scale) + ' km/h';

  $('mSigma').innerHTML = fmt(s.sigma, 2) + '<small> m/s</small>';
  $('mGate').textContent = s.gate_state;
  $('mGate').style.color = `var(--${TONE[s.gate_state] === 'null' ? 'null' : TONE[s.gate_state] === 'ok' ? 'ok' : TONE[s.gate_state] === 'warn' ? 'warn' : 'bad'})`;
  $('mStream').textContent = s.stream_state;

  const why = $('relWhy');
  if (s.reasons.length) {
    why.style.display = 'block';
    why.innerHTML = `<b>Why it is ${s.state.toLowerCase()}:</b> ` +
      s.reasons.map(r => `<code>${r}</code>`).join(', ') +
      `.<span class="src">Reported by the gate, not inferred by the UI.</span>`;
  } else why.style.display = 'none';

  drawSpark($('spark'), S.slice(Math.max(0, i - 59), i + 1).map(x => x.sigma), cuts);
  $('sparkSpan').textContent = 'last ' + Math.min(60, i + 1) + ' samples · 10 Hz';

  // positioning
  $('fusChip').className = 'chip ' + (FUSE[s.fusion_state] || 'null');
  $('fusChip').innerHTML = '<span class="dot"></span>' + s.fusion_state;
  $('pSource').textContent = s.fix_source || '—';
  $('pRadius').textContent = s.radius95_m == null ? '—' : fmt(s.radius95_m, 1) + ' m';
  $('pAge').textContent = s.gnss_age_s == null ? '—' : fmt(s.gnss_age_s, 1) + ' s';
  $('pHead').textContent = s.heading_deg == null ? 'unknown'
    : Math.round(s.heading_deg) + '° ±' + fmt(s.heading_sigma_deg, 0) + '°';
  $('pLatLon').textContent = s.lat == null ? '—' : s.lat.toFixed(5) + ', ' + s.lon.toFixed(5);

  // map with the real recorded track and a moving cursor
  const track = D.trips.track;
  drawMap($('mapLive'), track, {
    cursor: s.lat ? [s.lat, s.lon] : null, radiusPx: 26, scaleEl: $('mapScale')
  });
  const recS = (D.trips.detail ? D.trips.detail.active_duration_s : 0)
    + (s.t_us - S[0].t_us) / 1e6;
  $('mapChips').innerHTML =
    chip('REC ' + dur(recS), 'bad', true) +
    chip(s.fusion_state, FUSE[s.fusion_state] || 'null');

  // guidance advances with the replayed drive, so the card stays coherent
  if (!D.route.error) {
    // The replay is a window from the middle of a recorded drive, so guidance
    // starts partway along the route rather than at the kerb.
    const moved = S.slice(0, i + 1).reduce((a, x) => a + (x.speed_mps || 0) * 0.1, 0);
    renderNavHeader((ROUTE_START + moved) % D.route.distance_m);
  }

  // top bar: replay is always explicitly labelled.
  $('statusChips').innerHTML =
    chip('REPLAY', 'warn') +
    chip('REC', 'bad', true) +
    chip(s.state, tone) +
    chip(s.fusion_state, FUSE[s.fusion_state] || 'null') +
    chip('10 Hz', 'null');
}

/* A real route emits a manoeuvre at every intersection, so a 12 km route carries
   57 of them and most read "Continue onto <same road>". Collapsing consecutive
   continues on one road is a display decision -- the underlying list is untouched
   and the count is still reported. */
function collapse(maneuvers) {
  const out = [];
  for (const m of maneuvers) {
    const prev = out[out.length - 1];
    if (prev && m.kind === 'continue' && prev.road_name && m.road_name === prev.road_name) continue;
    out.push(m);
  }
  return out;
}

/* ---------- navigation header (route screen drives it) ---------- */
function renderNavHeader(alongM) {
  const R = D.route;
  if (R.error) {
    $('navChip').className = 'chip bad'; $('navChip').textContent = 'NO_ROUTE';
    $('manRoad').textContent = R.error;
    $('manIcon').innerHTML = ICON.arrive;
    return;
  }
  const along = Math.max(0, Math.min(alongM || 0, R.distance_m));
  const shown = collapse(R.maneuvers);
  const next = shown.find(m => m.distance_along_m > along + 1) || shown[shown.length - 1];
  const arrived = along >= R.distance_m - 30;
  const state = arrived ? 'ARRIVED' : 'ACTIVE';

  $('manIcon').innerHTML = ICON[next.kind] || ICON.continue;
  $('manDist').textContent = arrived ? 'Arrived' : km(Math.max(0, next.distance_along_m - along));
  $('manRoad').textContent = next.road_name || next.instruction;
  $('navChip').className = 'chip ' + NAVT[state];
  $('navChip').textContent = state;
  $('navRem').textContent = km(R.distance_m - along);
  $('navEta').textContent = R.duration_s
    ? dur(R.duration_s * (1 - along / R.distance_m)) : '—';
  $('navTrav').textContent = km(along);
  $('manProg').style.width = (along / R.distance_m * 100).toFixed(1) + '%';
}

/* ---------- route screen ---------- */
function renderRoute() {
  const R = D.route;
  if (R.error) { $('manList').innerHTML = `<div class="bd note warn">${R.error}</div>`; return; }
  drawMap($('mapRoute'), R.polyline);
  $('routeRegion').textContent = D.regions.regions[0].region_id;
  $('rDist').textContent = km(R.distance_m);
  $('rTime').textContent = R.duration_s ? dur(R.duration_s) : '—';
  $('rMan').textContent = R.maneuvers.length;
  const shown = collapse(R.maneuvers);
  $('rLegs').textContent = R.n_legs + ' legs · ' + shown.length + ' of ' +
    R.maneuvers.length + ' shown';
  $('manList').innerHTML = shown.map(m => `
    <div class="mrow">
      <div class="mi">${ICON[m.kind] || ICON.continue}</div>
      <div class="mt">${m.instruction}</div>
      <div class="md">${km(m.distance_along_m)}</div>
    </div>`).join('');
}

/* ---------- trips ---------- */
function renderTrips() {
  const T = D.trips;
  $('tripList').innerHTML = T.items.map(t => {
    const mix = t.prediction_state_counts || {};
    const tot = Object.values(mix).reduce((a, b) => a + b, 0) || 1;
    return `<button class="item" data-trip="${t.trip_id}">
      <div class="t">
        <h2>${km(t.distance_m)}</h2>
        ${chip(t.state, t.state === 'COMPLETED' ? 'ok' : t.state === 'FAILED' ? 'bad' : 'warn')}
      </div>
      <div class="lab" style="margin:5px 0 9px">
        ${dur(t.active_duration_s)} recording · ${fmt((t.average_speed_mps || 0) * 3.6, 0)} km/h avg
        · ${t.sample_count.toLocaleString()} samples
      </div>
      <div class="mix">${Object.keys(MIXC).map(k =>
        mix[k] ? `<i style="width:${(mix[k] / tot * 100).toFixed(2)}%;background:${MIXC[k]}"></i>` : '').join('')}</div>
    </button>`;
  }).join('');
  document.querySelectorAll('[data-trip]').forEach(b =>
    b.addEventListener('click', () => showTrip(b.dataset.trip)));
  if (T.detail) showTrip(T.detail.trip_id);
}

function showTrip(id) {
  const d = D.trips.detail; if (!d || d.trip_id !== id) return;
  $('tripDetail').style.display = 'block';
  $('tdState').className = 'chip ' + (d.state === 'COMPLETED' ? 'ok' : 'warn');
  $('tdState').textContent = d.state;
  $('tdDist').textContent = km(d.distance_m);
  $('tdActive').textContent = dur(d.active_duration_s);
  $('tdAvg').textContent = fmt((d.average_speed_mps || 0) * 3.6, 0) + ' km/h';
  $('tdSamples').textContent = d.sample_count.toLocaleString();
  $('tdValid').textContent = d.valid_position_count.toLocaleString() +
    ` (${(d.valid_position_count / d.sample_count * 100).toFixed(1)}%)`;
  $('tdSpan').textContent = dur(d.elapsed_duration_s) + ' / ' + dur(d.active_duration_s);
  $('tdSigma').textContent = fmt(d.model_mean_sigma, 2) + ' m/s';
  $('tdInt').textContent = d.interruptions;
  $('tdId').textContent = d.trip_id;
  const mix = d.prediction_state_counts || {};
  const tot = Object.values(mix).reduce((a, b) => a + b, 0) || 1;
  $('tdMix').innerHTML = Object.keys(MIXC).map(k =>
    mix[k] ? `<i style="width:${(mix[k] / tot * 100).toFixed(2)}%;background:${MIXC[k]}"></i>` : '').join('');
  $('tdMixKey').innerHTML = Object.keys(MIXC).filter(k => mix[k]).map(k =>
    `<span><i style="background:${MIXC[k]}"></i>${k} ${(mix[k] / tot * 100).toFixed(1)}%</span>`).join('');
  drawMap($('mapTrip'), D.trips.track);
}

/* ---------- maps ---------- */
function renderMaps() {
  const R = D.regions;
  $('regOk').textContent = R.validation.ok ? 'All verified' : R.validation.invalid.join(', ');
  $('regOk').className = 'chip ' + (R.validation.ok ? 'ok' : 'bad');
  $('regList').innerHTML = R.regions.map(r => `
    <div class="row" style="align-items:flex-start">
      <div>
        <h3>${r.region_id}</h3>
        <div class="lab" style="margin-top:3px">
          ${r.extent.lat_min.toFixed(2)}–${r.extent.lat_max.toFixed(2)}N ·
          ${Math.abs(r.extent.lon_min).toFixed(2)}W–${Math.abs(r.extent.lon_max).toFixed(2)}E
        </div>
        <div class="lab" style="margin-top:4px">
          ${(r.stats.segments || 0).toLocaleString()} segments ·
          ${Math.round(r.stats.length_km || 0).toLocaleString()} km of road
        </div>
      </div>
      <div style="text-align:right">
        ${chip(r.routable ? 'Routable' : 'No graph', r.routable ? 'ok' : 'warn')}
        <div class="v" style="margin-top:6px">${bytes(r.bytes)}</div>
      </div>
    </div>`).join('');
  $('regBytes').textContent = bytes(R.total_bytes);
  $('regFree').textContent = bytes(R.free_bytes);
  const bps = D.measured.recorded_drive?.bytes_per_sample || 0;
  $('storNote').innerHTML = `Recording costs <b>${(bps / 1024).toFixed(1)} KB per sample</b> —
    about ${bytes(bps * 36000)} per hour at 10 Hz, or ${bytes(bps * 864000)} for a full day.
    Trim old trips before long drives.<span class="src">Measured over a 108,000-sample replay.</span>`;
  const m = R.unrouted_assets || [];
  $('mwmCount').textContent = m.length + ' files · ' + bytes(m.reduce((a, b) => a + b.bytes, 0));
  $('mwmList').innerHTML = m.map(a => `
    <div class="row"><span class="k">${a.name}</span><span class="v muted">${bytes(a.bytes)}</span></div>`).join('');
}

/* ---------- system ---------- */
function renderSystem() {
  const st = D.status, h = st.health, M = D.measured;
  const bad = h.degraded || [];
  $('healthChip').className = 'chip ' + (bad.length ? 'bad' : 'ok');
  $('healthChip').textContent = bad.length ? bad.length + ' degraded' : 'All healthy';
  const subs = [
    ['Positioning', 'positioning', 'Sensors, calibration, fusion'],
    ['Navigation', 'navigation', 'Offline map, routing, map matching'],
    ['Recording', 'recording', 'Trip capture and local database']
  ];
  $('subList').innerHTML = subs.map(([name, key, sub]) => {
    const ok = h[key];
    return `<div class="sub">
      <div class="sv ${ok ? 'ok' : 'bad'}"></div>
      <div class="bodyc">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:10px">
          <h3>${name}</h3>${chip(ok ? 'Healthy' : 'Degraded', ok ? 'ok' : 'bad', true)}
        </div>
        <div class="lab" style="margin-top:4px">${sub}</div>
        ${h.reasons[key] ? `<div class="note warn" style="margin-top:8px">${h.reasons[key]}</div>` : ''}
      </div></div>`;
  }).join('');

  if (st.recovered_trips && st.recovered_trips.length) {
    $('recoveryCard').style.display = 'block';
    $('recTitle').textContent = st.recovered_trips.length + ' interrupted trip';
    $('recBody').textContent = 'A trip was still recording when the app stopped. ' +
      'Everything already written survived; it was reopened as PAUSED rather than ' +
      'resumed, because the gap cannot be reconstructed.';
  }

  const rd = M.recorded_drive || {}, ft = M.frozen_test || {};
  $('mReliable').textContent = rd.gate_reliable_fraction != null
    ? (rd.gate_reliable_fraction * 100).toFixed(1) + '% of samples' : '—';
  $('mRmse').textContent = ft.retained_rmse != null
    ? fmt(ft.retained_rmse, 2) + ' m/s (from ' + fmt(ft.ungated_rmse, 2) + ')' : '—';
  $('mDr').textContent = rd.dead_reckoning_horizon_s != null
    ? fmt(rd.dead_reckoning_horizon_s, 1) + ' s' : '—';
  $('mLat').textContent = rd.latency_p50_ms != null
    ? fmt(rd.latency_p50_ms, 2) + ' / ' + fmt(rd.latency_p99_ms, 2) + ' ms' : '—';
  $('mBytes').textContent = rd.bytes_per_sample
    ? (rd.bytes_per_sample / 1024).toFixed(1) + ' KB/sample' : '—';
  $('measuredNote').innerHTML =
    `The gate accepts about <b>${((rd.gate_reliable_fraction || 0) * 100).toFixed(0)}%</b> of
     real driving samples. A speed shown only when RELIABLE would be blank most of the
     time, so this console shows DEGRADED and UNRELIABLE readings too — labelled, never
     hidden. About 1% of accepted predictions are still more than 5 m/s out.
     <span class="src">${rd.source || ''} · ${ft.source || ''}</span>`;

  const f = st.frozen || {};
  $('frozenChip').className = 'chip ' + (f.ok && f.checkpoint_frozen ? 'ok' : 'bad');
  $('frozenChip').textContent = f.ok ? f.checked + ' artifacts verified' : 'Mismatch';
  $('fSha').textContent = (f.checkpoint_sha256 || '').slice(0, 24) + '…';
  $('fGate').textContent = 'σ < ' + fmt(D.gate.sigma_reliable, 2) + ' / ' + fmt(D.gate.sigma_degraded, 2);
  $('fNet').textContent = st.network_used === false ? 'never' : 'not reported';
}

/* ---------- tabs ---------- */
const TABS = [['drive', 'Drive', 'Live drive'], ['route', 'Route', 'Route'],
  ['trips', 'Trips', 'Trips'], ['maps', 'Maps', 'Map regions'], ['system', 'System', 'System']];

function go(id) {
  if (window.OfflineDrive && window.LiveConsole.isLive()) return;
  TABS.forEach(([k]) => $('s-' + k).classList.toggle('on', k === id));
  document.querySelectorAll('nav.tabs button').forEach(b => b.classList.toggle('on', b.dataset.k === id));
  $('screenTitle').textContent = (TABS.find(t => t[0] === id) || [])[2] || '';
  if (id === 'route') renderRoute();
  if (id === 'trips') { renderTrips(); drawMap($('mapTrip'), D.trips.track); }
  if (id === 'maps') renderMaps();
  if (id === 'system') renderSystem();
  if (id === 'drive') renderLive();
}

/* ---------- boot ---------- */
async function bootReplay() {
  clearInterval(timer);
  const names = ['gate', 'status', 'live', 'trips', 'regions', 'route', 'measured'];
  const got = await Promise.all(names.map(n =>
    fetch(`data/${n}.json`).then(r => r.json()).catch(() => null)));
  if (window.OfflineDrive && window.LiveConsole.isLive()) return;
  names.forEach((n, i) => D[n] = got[i]);
  if (!D.live) {
    document.querySelector('main').innerHTML =
      `<div class="card"><div class="bd note warn">Fixtures not found. Run
       <code>.venv/bin/python -m scripts.export_frontend_fixtures</code> and serve this
       directory over http — <code>file://</code> blocks the fetch.</div></div>`;
    return;
  }
  $('modelVer').textContent = (D.status.model_version || 'G2_OFFLINE_V1') + ' · REPLAY';
  $('tabs').innerHTML = TABS.map(([k, label]) =>
    `<button data-k="${k}" class="${k === 'drive' ? 'on' : ''}">${ICON[k]}<span>${label}</span></button>`).join('');
  document.querySelectorAll('nav.tabs button').forEach(b => {
    b.addEventListener('click', () => go(b.dataset.k));
    // iOS double-tap-to-zoom treats two quick tab taps as a zoom gesture
    b.addEventListener('touchend', e => { e.preventDefault(); go(b.dataset.k); },
      { passive: false });
  });
  if (!D.route.error) ROUTE_START = D.route.distance_m * 0.34;
  renderNavHeader(ROUTE_START);
  go('drive');
  timer = setInterval(() => { tick++; if ($('s-drive').classList.contains('on')) renderLive(); }, 500);
  let rt = null;
  addEventListener('resize', () => {
    // Safari's collapsing toolbar fires resize continuously while scrolling
    clearTimeout(rt);
    rt = setTimeout(() => go(TABS.find(t => $('s-' + t[0]).classList.contains('on'))[0]), 150);
  });
  addEventListener('orientationchange', () => setTimeout(() =>
    go(TABS.find(t => $('s-' + t[0]).classList.contains('on'))[0]), 250));
}
if (window.OfflineDrive) {
  window.LiveConsole.boot({replay:bootReplay, pauseReplay:()=>{clearInterval(timer); timer=null;}});
} else bootReplay();
})();
