'use strict';
/* Live-demo dashboard. No libraries: events arrive over SSE, the whole screen is derived from the event
   list on every repaint (a 2-hour run is a few thousand events), and the charts are hand-built SVG. */

const C = { ink: '#14242B', muted: '#5B676D', rule: '#BEC3C5', grid: '#E0DCD3', idle: '#E6E2DA', band: '#F3EFE6',
  blueL: '#86BCE6', blue: '#2F6DB0', peach: '#EAAA7E', orange: '#D0682A', dorange: '#A9501C', plum: '#6B2C53',
  mauve: '#B47AA9', white: '#FFFFFF', bg: '#FBF9F4' };

const S = { events: [], lastSeq: 0, epoch: null, lastMsg: 0, clockBase: 0, clockWall: 0,
  dirty: true, M: null, videoKey: '', selected: null, pinnedAt: -1e9, connected: false };

// ------------------------------------------------------------------ transport
function connect() {
  const es = new EventSource('/api/stream');
  es.addEventListener('history', (m) => {
    const d = JSON.parse(m.data);
    if (d.epoch !== S.epoch || d.since === 0) { S.events = []; S.lastSeq = 0; S.epoch = d.epoch; S.videoKey = ''; }
    ingest(d.events);
  });
  es.onmessage = (m) => ingest([JSON.parse(m.data)]);
  es.onopen = () => { S.connected = true; };
  es.onerror = () => { S.connected = false; S.dirty = true; };
}
function ingest(evs) {
  for (const e of evs) { if (e.seq > S.lastSeq) { S.events.push(e); S.lastSeq = e.seq; } }
  S.lastMsg = performance.now();
  S.dirty = true;
}

// ------------------------------------------------------------------ formatting
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const r1 = (v) => Math.round(v * 10) / 10;
const pad = (n) => String(n).padStart(2, '0');
function clock(sec) { sec = Math.max(0, Math.floor(sec)); return `${Math.floor(sec / 3600)}:${pad(Math.floor(sec / 60) % 60)}:${pad(sec % 60)}`; }
function hm(sec) { sec = Math.max(0, Math.round(sec)); return `${Math.floor(sec / 3600)}:${pad(Math.floor(sec / 60) % 60)}`; }
function durFull(sec) { return dur(sec); }
function dur(sec) {
  if (sec == null || !isFinite(sec)) return '–';
  if (sec < 1) return `${r1(sec * 1000)} ms`;
  if (sec < 60) return `${sec < 10 ? r1(sec) : Math.round(sec)} s`;
  if (sec < 3600) { const m = Math.floor(sec / 60), s = Math.round(sec % 60); return s ? `${m} min ${s} s` : `${m} min`; }
  return `${Math.floor(sec / 3600)} h ${pad(Math.round(sec / 60) % 60)} min`;
}
function ago(sec) {
  if (sec < 5) return 'just now';
  if (sec < 60) return `${Math.round(sec)} s ago`;
  if (sec < 3600) return `${Math.round(sec / 60)} min ago`;
  return `${r1(sec / 3600)} h ago`;
}
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
const num = (n) => n.toLocaleString('en-US');

// ------------------------------------------------------------------ the model: everything derived from events
function derive(all) {
  let i0 = -1;
  for (let i = all.length - 1; i >= 0; i--) if (all[i].type === 'run_start') { i0 = i; break; }
  const ev = i0 >= 0 ? all.slice(i0) : all;
  const run = i0 >= 0 ? all[i0] : null;
  const M = { run, t0: run ? run.t : (ev.length ? ev[0].t : 0), maxT: 0, rounds: new Map(), eps: new Map(),
    calls: new Map(), stages: [], open: new Map(), last: {}, losses: new Map(), dec: [], videos: [], gates: [],
    deploys: [], gpu: {}, ended: null, curRound: 0 };
  const R = (n) => {
    if (n == null || n < 1) return null;
    let r = M.rounds.get(n);
    if (!r) {
      r = { n, t0: null, t1: null, calls: 0, demoCalls: 0, labelCalls: 0, teacherSteps: 0, studentSteps: 0,
        practice: [0, 0], unsure: 0, decN: 0, gate: null, end: null, tierSteps: null };
      M.rounds.set(n, r);
    }
    return r;
  };
  for (const e of ev) {
    if (typeof e.t === 'number' && e.t > M.maxT) M.maxT = e.t;
    switch (e.type) {
      case 'round_start': { const r = R(e.round); if (r) { r.t0 = e.t; M.curRound = e.round; } break; }
      case 'round_end': { const r = R(e.round); if (r) { r.t1 = e.t; r.end = e; } break; }
      case 'episode': {
        let x = M.eps.get(e.id);
        if (!x) { x = { id: e.id, kind: e.kind, start: e.start_id, model: e.model, round: e.round, t0: e.t, t1: null }; M.eps.set(e.id, x); }
        if (e.phase === 'end') {
          Object.assign(x, { t1: e.t, success: !!e.success, ss: e.student_steps || 0, ts: e.teacher_steps || 0 });
          if (x.t0 == null) x.t0 = e.t;
          const r = R(x.kind === 'practice' ? M.curRound : (e.round ?? M.curRound));
          if (r && x.kind === 'practice') { r.studentSteps += x.ss; r.practice[1]++; if (x.success) r.practice[0]++; }
          if (r && x.kind === 'demo') r.teacherSteps += x.ts;
        }
        break;
      }
      case 'teacher': {
        let c = M.calls.get(e.id);
        if (!c) {
          c = { id: e.id, kind: e.kind, round: e.round, start: e.start_id, t0: e.t, t1: null };
          M.calls.set(e.id, c);
          const r = R(e.round ?? M.curRound);
          if (r) { r.calls++; if (e.kind === 'label') r.labelCalls++; else r.demoCalls++; }
        }
        if (e.phase === 'end') Object.assign(c, { t1: e.t, ok: e.ok, used: e.used, server_s: e.server_s });
        break;
      }
      case 'stage': {
        const key = `${e.name}|${e.candidate || ''}`;
        if (e.phase === 'start') {
          const s = { name: e.name, round: e.round, cand: e.candidate, t0: e.t, t1: null, start: e, prog: null, end: null };
          M.open.set(key, s); M.stages.push(s); M.last[e.name] = s;
        } else if (e.phase === 'progress') {
          const s = M.open.get(key); if (s) s.prog = e;
        } else if (e.phase === 'end') {
          let s = M.open.get(key);
          if (!s) { s = { name: e.name, round: e.round, cand: e.candidate, t0: e.t - (e.seconds || 0), start: e }; M.stages.push(s); }
          s.t1 = e.t; s.end = e; M.open.delete(key); M.last[e.name] = s;
          if (e.name === 'gate') { M.gates.push(e); const r = R(e.round); if (r) r.gate = e; }
          if (e.name === 'tier' && e.student_steps != null) { const r = R(e.round); if (r) r.tierSteps = e.student_steps; }
          if (e.name === 'tier' && e.states != null && e.flagged != null) { const r = R(e.round); if (r) { r.unsure = e.flagged; r.decN = e.states; r.fromTier = true; } }
        } else if (e.phase === 'skip') {
          const s = { name: e.name, round: e.round, t0: e.t, t1: e.t, skip: e.reason || 'no reason given', skipDetail: e.detail };
          M.stages.push(s); M.last[e.name] = s;
        }
        break;
      }
      case 'loss': {
        const key = `${e.round}|${e.candidate}`;
        let L = M.losses.get(key);
        if (!L) { L = { round: e.round, cand: e.candidate, pts: [] }; M.losses.set(key, L); }
        L.pts.push([e.step, e.loss]);
        break;
      }
      case 'decisions': {
        M.dec.push(e);
        const r = R(M.curRound); if (r && !r.fromTier) { r.unsure += e.handoffs || 0; r.decN += e.n || 0; }
        break;
      }
      case 'deployed': M.deploys.push(e); break;
      case 'video': M.videos.push(e); break;
      case 'gpu': M.gpu[e.src] = e; break;
      case 'run_end': M.ended = e; break;
      default: break;
    }
  }
  M.planned = (run?.planned_min ?? 120) * 60;
  M.speed = run?.speed || 1;
  return M;
}

function nowT(M) {
  if (M.ended) return M.ended.t;
  if (S.once) return M.maxT;
  if (M.maxT > S.clockBase) { S.clockBase = M.maxT; S.clockWall = performance.now(); }
  const run = (performance.now() - S.clockWall) / 1000 * M.speed;
  return S.clockBase + Math.min(run, 15 * M.speed);
}

// deployed success over time: the warm start first, then each deployed model's measured success
function successSeries(M) {
  const b = M.run?.baseline;
  const pts = b ? [{ t: M.t0, succ: b.succ, n: b.n, model: b.model || 'warm start', base: true, label: b.label }] : [];
  for (const d of M.deploys) pts.push({ t: d.t, succ: d.succ, n: d.n, model: d.model, round: d.round, val: d.val, report: d.report });
  return pts;
}
const successAt = (pts, t) => { let v = null; for (const p of pts) if (p.t <= t) v = p; return v; };

function steady(M) {
  const cfg = M.run?.steady;
  if (!cfg) return null;
  const pts = successSeries(M);
  const done = [...M.rounds.values()].filter((r) => r.end).sort((a, b) => a.n - b.n);
  let reachedAt = null, st = null;
  done.forEach((r, i) => {
    let quiet = 0;
    for (let j = i; j >= 0 && !done[j].end.deployed; j--) quiet++;
    const now = successAt(pts, r.t1)?.succ ?? 0;
    const k = i - cfg.rounds_without_deploy;
    const before = k >= 0 ? (successAt(pts, done[k].t1)?.succ ?? 0) : (pts[0]?.succ ?? 0);
    const change = now - before;
    const ok = quiet >= cfg.rounds_without_deploy && r.calls <= cfg.max_teacher_calls && Math.abs(change) <= cfg.max_change;
    st = { round: r.n, quiet, calls: r.calls, change, ok };
    if (ok && reachedAt == null) reachedAt = { t: r.t1, round: r.n };
    if (!ok) reachedAt = null;
  });
  return { cfg, st, reachedAt };
}

// ------------------------------------------------------------------ svg helpers
const size = (el) => ({ w: Math.max(10, el.clientWidth), h: Math.max(10, el.clientHeight) });
const svg = (w, h, body) => `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${body}</svg>`;
const ln = (x1, y1, x2, y2, c, sw = 1, x = '') => `<line x1="${r1(x1)}" y1="${r1(y1)}" x2="${r1(x2)}" y2="${r1(y2)}" stroke="${c}" stroke-width="${sw}" ${x}/>`;
const rc = (x, y, w, h, fill, x2 = '') => `<rect x="${r1(x)}" y="${r1(y)}" width="${r1(Math.max(w, 0.8))}" height="${r1(Math.max(h, 0))}" fill="${fill}" ${x2}/>`;
const tx = (x, y, s, o = {}) => `<text x="${r1(x)}" y="${r1(y)}" font-size="${o.size || 12}" fill="${o.fill || C.muted}" text-anchor="${o.anchor || 'start'}" font-weight="${o.weight || 400}"${o.extra || ''}>${esc(s)}</text>`;
const tip = (s) => ` data-tip="${esc(s)}"`;
function niceStep(v) { if (!isFinite(v) || v <= 0) return 1; const p = Math.pow(10, Math.floor(Math.log10(v))); for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p; return 10 * p; }
function niceMax(v) { if (!isFinite(v) || v <= 0) return 1; const p = Math.pow(10, Math.floor(Math.log10(v))); for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p; return 10 * p; }
const empty = (el, msg) => { el.innerHTML = `<div class="empty">${esc(msg)}</div>`; };

// ------------------------------------------------------------------ header + right-now strip
function renderHeader(M, now) {
  const el = (id) => document.getElementById(id);
  const elapsed = M.run ? now - M.t0 : 0;
  el('clock').textContent = clock(elapsed);
  const rn = M.curRound;
  el('roundlabel').textContent = !M.run ? 'waiting for the run to start'
    : M.ended ? `run finished after ${rn} rounds` : rn ? `round ${rn} in progress` : 'warming up · round 1 starts soon';
  const stale = (performance.now() - S.lastMsg) / 1000;
  let feed = '';
  if (!S.connected && S.lastMsg === 0) feed = '<span class="feed-tag stale">Not connected</span><div class="feed-note">Start live_demo/server.py, then reload.</div>';
  else if (M.run?.simulated) feed = '';
  else if (M.run) {
    const m = M.run.machines || {};
    feed = `<span class="feed-tag live">Live</span><div class="feed-note">${esc(m.student || 'RTX 4090')} + ${esc(m.teacher || 'L40S')} · ${esc(M.run.task || '')}</div>`;
  }
  if (M.run && !M.ended && stale > 30) feed = `<span class="feed-tag stale">No data for ${Math.round(stale)} s</span><div class="feed-note">Check the RTX 4090 loop and the SSH tunnel. The screen resumes on its own.</div>`;
  el('feed').innerHTML = feed;

  if (!M.run) { el('now').innerHTML = '<div>Waiting for the RTX 4090 to send <b>run_start</b>.</div><div></div><div></div>'; return; }
  const open = [...M.eps.values()].filter((x) => x.t1 == null);
  const acts = [];
  const tr = M.last.train;
  if (tr && tr.t1 == null && !tr.skip) {
    const p = tr.prog; const steps = tr.start?.steps;
    acts.push(`training a new model${p && steps ? ` (update ${num(p.step)} of ${num(steps)})` : ''}`);
  }
  for (const k of ['gate', 'report']) {
    const s = M.last[k];
    if (s && s.t1 == null && !s.skip) {
      const total = k === 'gate' ? 20 * (s.start?.candidates?.length || 1) : 20;
      const done = [...M.eps.values()].filter((x) => x.kind === k && x.round === s.round && x.t1 != null).length;
      acts.push(`${k === 'gate' ? 'gate test' : 'report test'} episode ${Math.min(done + 1, total)} of ${total}`);
    }
  }
  const pr = open.find((x) => x.kind === 'practice') ||
    [...M.eps.values()].filter((x) => x.kind === 'practice' && x.t1 != null && now - x.t1 < 10).pop();
  if (pr) acts.push('student practicing');
  const demos = open.filter((x) => x.kind === 'demo');
  if (demos.length) acts.push(`${demos.length} teacher demo${demos.length > 1 ? 's' : ''} in the sim`);
  const g = (src) => { const x = M.gpu[src]; return x && x.util != null ? `<span class="gpu">GPU ${Math.round(x.util)}%<span class="sep"></span>${x.mem_gb} / ${x.mem_total_gb} GB</span>` : ''; };
  const waiting = [...M.calls.values()].filter((c) => c.t1 == null);
  const oldest = waiting.length ? Math.max(...waiting.map((c) => now - c.t0)) : 0;
  const teacher = waiting.length ? `PEAR answering ${waiting.length} request${waiting.length > 1 ? 's' : ''} (oldest ${Math.round(oldest)} s)` : 'PEAR idle';
  const fresh = S.lastMsg ? (performance.now() - S.lastMsg) / 1000 : Infinity;
  el('now').innerHTML =
    `<div><b>${esc(M.run.machines?.student || 'RTX 4090')}</b>${acts.join('<span class="sep"></span>') || 'idle'}${g('rtx4090')}</div>` +
    `<div><b>${esc(M.run.machines?.teacher || 'L40S')}</b>${teacher}${g('l40s')}</div>` +
    `<div class="fresh${fresh > 30 ? ' late' : ''}">${fresh === Infinity ? 'no data yet' : `updated ${ago(fresh)}`}</div>`;
}

// ------------------------------------------------------------------ (a) success over time
function renderSuccess(M, now) {
  const el = document.getElementById('success');
  const pts = successSeries(M);
  const big = document.getElementById('bignum');
  if (!pts.length) { empty(el, 'Waiting for the warm-start baseline.'); big.innerHTML = ''; return; }
  const cur = pts[pts.length - 1];
  big.innerHTML = `<span class="n">${cur.succ}/${cur.n}</span>`;
  const st = steady(M);
  renderSteady(M, st);
  const { w, h } = size(el);
  const L = 50, Rm = 66, T = 26, B = 24;   // T leaves a strip above the plot for the round names
  const X = Math.max(M.planned, now - M.t0);
  const n = cur.n || 40;
  const x = (t) => L + (t - M.t0) / X * (w - L - Rm);
  const y = (v) => T + (1 - v / n) * (h - T - B);
  let s = '';
  // rounds: a line where each starts, its name centred over its span
  const rs = [...M.rounds.values()].filter((r) => r.t0 != null).sort((a, b) => a.n - b.n);
  rs.forEach((r, i) => {
    const x0 = x(r.t0), x1 = Math.min(x(rs[i + 1]?.t0 ?? now), w - Rm);
    s += ln(x0, T, x0, h - B, C.grid, 1);
    if (x1 - x0 >= 20) s += tx((x0 + x1) / 2, T - 8, `R${r.n}`, { anchor: 'middle', size: 11 });
  });
  for (let v = 0; v <= n; v += n / 4) {
    s += ln(L, y(v), w - Rm, y(v), v === 0 ? C.ink : C.grid, v === 0 ? 0.8 : 0.6);
    s += tx(L - 6, y(v) + 4, `${v}`, { anchor: 'end', size: 11.5 });
  }
  for (let m = 0; m <= X / 60 + 0.01; m += 30) s += tx(x(M.t0 + m * 60), h - B + 15, hm(m * 60), { anchor: m === 0 ? 'start' : 'middle', size: 11.5 });
  // gate decisions that kept the current model
  for (const g of M.gates) {
    if (g.deployed) continue;
    const at = successAt(pts, g.t);
    const best = (g.results || []).reduce((a, b) => (b.succ > (a?.succ ?? -1) ? b : a), null);
    if (at) s += `<circle cx="${r1(x(g.t))}" cy="${r1(y(at.succ))}" r="4" fill="${C.bg}" stroke="${C.mauve}" stroke-width="1.6"${tip(`Round ${g.round}: gate kept the current model\nbest new model ${best ? `${best.succ}/20` : '–'} vs current ${g.current?.succ}/20 (needs +${g.margin ?? 2})`)}/>`;
  }
  // step line
  const tEnd = Math.min(now, M.t0 + X);
  let d = `M${r1(x(pts[0].t))} ${r1(y(pts[0].succ))}`;
  for (let i = 1; i < pts.length; i++) d += ` H${r1(x(pts[i].t))} V${r1(y(pts[i].succ))}`;
  d += ` H${r1(x(tEnd))}`;
  s += `<path d="${d}" fill="none" stroke="${C.orange}" stroke-width="2.2" stroke-linejoin="round"/>`;
  if (st?.reachedAt) {
    const xs = x(st.reachedAt.t);
    s += ln(xs, T, xs, h - B, C.ink, 1, 'stroke-dasharray="3 3"') + tx(xs + 4, h - B - 6, 'steady state', { size: 11.5, fill: C.ink, weight: 600 });
  }
  pts.forEach((p, i) => {
    const px = x(p.t), py = y(p.succ);
    const t = p.base ? `${p.label || 'warm start'}: ${p.succ}/${p.n}` : `Round ${p.round}: better model deployed\n${p.succ}/${p.n} = gate test ${p.val?.[0]}/20 + report test ${p.report?.[0]}/20\nat ${clock(p.t - M.t0)}`;
    s += `<circle cx="${r1(px)}" cy="${r1(py)}" r="${p.base ? 4.5 : 5}" fill="${p.base ? C.blueL : C.orange}" stroke="${C.bg}" stroke-width="1.5"${tip(t)}/>`;
    const lab = p.base ? `${p.succ}/${p.n} warm start` : `${p.succ}/${p.n}`;
    const last = i === pts.length - 1;
    s += tx(px + (p.base ? 7 : -6), py - 9, lab, { size: 12.5, fill: C.ink, weight: last ? 700 : 600, anchor: p.base ? 'start' : 'end' });
  });
  s += tx(w - Rm + 6, y(cur.succ) + 4, `${cur.succ}/${cur.n} now`, { size: 12, fill: C.ink, weight: 600 });
  s += `<text transform="translate(12 ${r1(T + (h - T - B) / 2)}) rotate(-90)" text-anchor="middle" font-size="11.5" fill="${C.muted}">successes of ${n}</text>`;
  el.innerHTML = svg(w, h, s);
}

function renderSteady(M, st) {
  const el = document.getElementById('steady');
  el.removeAttribute('data-tip');
  if (!st) { el.innerHTML = ''; return; }
  const c = st.cfg;
  const rule = `Rule: the gate found no better model for ${c.rounds_without_deploy} rounds in a row, the last round used ${c.max_teacher_calls} or fewer teacher calls, and success moved by at most ${c.max_change}/40 over those rounds.`;
  el.innerHTML = st.reachedAt
    ? `<span class="st yes"${tip(rule)}>Steady since ${clock(st.reachedAt.t - M.t0)}</span>`
    : `<span class="st no"${tip(rule)}>Steady state: not yet</span>`;
}

// ------------------------------------------------------------------ (b) teacher dependence per round
// teacher share of moves, as in rounds.jsonl: teacher demo moves / (those + the student's moves in the rollouts the
// round was tiered on). round_end may report both counts; otherwise demo turns so far vs the tier's student steps.
function share(r) {
  const t = r.end?.teacher_actions ?? r.teacherSteps;
  const s = r.end?.student_actions ?? r.tierSteps ?? r.studentSteps;
  return { t, s, v: t + s ? t / (t + s) : 0 };
}
function renderTeacher(M) {
  const el = document.getElementById('teacher');
  const rounds = [...M.rounds.values()].filter((r) => r.t0 != null).sort((a, b) => a.n - b.n);
  if (!rounds.length) { empty(el, 'Appears after the first round asks the teacher.'); return; }
  const { w, h } = size(el);
  const labW = 150, rowGap = 12, xAx = 16;
  const rows = [
    { key: 'calls', title: 'Teacher calls', note: 'demo turns + single-step labels' },
    { key: 'share', title: 'Teacher’s share of moves', note: 'demos vs student rollouts' },
    { key: 'unsure', title: 'Model inferences', title2: 'flagged unsure', note: 'by the uncertainty check' },
  ].filter((r) => r.key !== 'unsure' || rounds.some((x) => x.decN > 0));
  const rh = (h - xAx - rowGap * (rows.length - 1)) / rows.length;
  const slot = (w - labW) / Math.max(rounds.length, 6);
  const bw = Math.min(30, slot * 0.62);
  const xc = (i) => labW + slot * (i + 0.5);
  let s = '';
  const live = (r) => r.end == null;
  rows.forEach((row, k) => {
    const top = k * (rh + rowGap), base = top + rh;
    const vals = rounds.map((r) => row.key === 'calls' ? r.calls
      : row.key === 'share' ? share(r).v : (r.decN ? r.unsure / r.decN : 0));
    const vmax = row.key === 'calls' ? niceMax(Math.max(10, ...vals)) : niceMax(Math.max(0.1, ...vals));
    const y = (v) => base - v / vmax * (rh - 16);
    const t2 = row.title2 ? 15 : 0;
    s += tx(0, top + 13, row.title, { size: 13, fill: C.ink, weight: 600 }) + (t2 ? tx(0, top + 28, row.title2, { size: 13, fill: C.ink, weight: 600 }) : '') + tx(0, top + 28 + t2, row.note, { size: 11.5 });
    s += ln(labW - 4, base, w, base, C.ink, 0.8);
    rounds.forEach((r, i) => {
      const v = vals[i], x0 = xc(i) - bw / 2, so = live(r) ? ' so far' : '';
      const dash = live(r) ? ` stroke="${C.ink}" stroke-width="1" stroke-dasharray="2 2" fill-opacity="0.45"` : '';
      if (row.key === 'calls') {
        const yd = y(r.demoCalls), yl = y(r.demoCalls + r.labelCalls);
        s += rc(x0, yd, bw, base - yd, C.blue, dash + tip(`Round ${r.n}${so}: ${r.demoCalls} demo turns`));
        s += rc(x0, yl, bw, yd - yl, C.blueL, dash + tip(`Round ${r.n}${so}: ${r.labelCalls} single-step labels`));
        s += tx(xc(i), yl - 4, `${v}`, { anchor: 'middle', size: 12, fill: C.ink, weight: 600 });
      } else {
        const col = row.key === 'share' ? C.blue : C.mauve;
        const sh = share(r);
        const tipText = row.key === 'share' ? `Round ${r.n}${so}: teacher chose ${sh.t} of ${sh.t + sh.s} moves\n(its demos vs the student's rollouts this round)`
          : `Round ${r.n}${so}: ${r.unsure} of ${num(r.decN)} model inferences flagged unsure${r.fromTier ? '\n(practice states above round 1\'s uncertainty threshold)' : ''}`;
        s += rc(x0, y(v), bw, base - y(v), col, dash + tip(tipText));
        s += tx(xc(i), y(v) - 4, pct(v, v < 0.1 && v > 0 ? 1 : 0), { anchor: 'middle', size: 12, fill: C.ink, weight: 600 });
      }
    });
  });
  rounds.forEach((r, i) => { s += tx(xc(i), h - 2, `R${r.n}${live(r) ? '*' : ''}`, { anchor: 'middle', size: 12 }); });
  el.innerHTML = svg(w, h, s);
}

// ------------------------------------------------------------------ (d) training loss
function renderLoss(M) {
  const el = document.getElementById('loss');
  const curves = [...M.losses.values()].filter((c) => c.pts.length);
  if (!curves.length) { empty(el, 'Appears when the first candidate trains.'); return; }
  const { w, h } = size(el);
  const L = 44, Rm = 96, T = 10, B = 40;
  const xs = curves.flatMap((c) => c.pts.map((p) => p[0])).filter(isFinite);
  const ys = curves.flatMap((c) => c.pts.map((p) => p[1])).filter(isFinite);
  if (!xs.length || !ys.length) { empty(el, 'Appears when the first candidate trains.'); return; }
  const xmax = niceMax(Math.max(...xs));
  const lo = Math.min(...ys), hi = Math.max(...ys);
  let ymin, ymax, ystep;
  if (lo >= 0) {
    ystep = niceStep(Math.max(hi, 1e-6) / 3);
    ymin = 0;
    ymax = ystep * Math.ceil(Math.max(hi, ystep) / ystep);
  } else {
    const span = hi > lo ? hi - lo : Math.max(Math.abs(hi) * 0.2, 1);
    ystep = niceStep(span / 4);
    ymin = ystep * Math.floor(lo / ystep);
    ymax = ystep * Math.ceil(hi / ystep);
    if (ymax <= ymin) ymax = ymin + ystep;
  }
  const x = (v) => L + v / xmax * (w - L - Rm);
  const y = (v) => T + (1 - (v - ymin) / (ymax - ymin)) * (h - T - B);
  const gateOf = new Map(M.gates.map((g) => [g.round, g]));
  const status = (c) => { const g = gateOf.get(c.round); return !g ? 'pending' : g.deployed === c.cand ? 'deployed' : 'rejected'; };
  let s = '';
  for (let v = ymin, k = 0; v <= ymax + ystep * 1e-6 && k < 20; v += ystep, k++) {
    const vv = Math.abs(v) < 1e-9 ? 0 : v;
    s += ln(L, y(vv), w - Rm, y(vv), k ? C.grid : C.ink, k ? 0.6 : 0.8) + tx(L - 6, y(vv) + 4, `${+vv.toFixed(2)}`, { anchor: 'end', size: 11.5 });
  }
  for (let k = 0; k <= 4; k++) s += tx(x(xmax * k / 4), h - B + 15, num(xmax * k / 4), { anchor: k === 0 ? 'start' : 'middle', size: 11.5 });
  s += tx((L + w - Rm) / 2, h - B + 33, 'Update steps', { anchor: 'middle', size: 12 });
  const order = { rejected: 0, deployed: 1, pending: 2 };
  const sorted = curves.slice().sort((a, b) => order[status(a)] - order[status(b)] || a.round - b.round);
  const lastRound = Math.max(...curves.map((c) => c.round));
  for (const c of sorted) {
    const st = status(c);
    const col = st === 'pending' ? C.orange : st === 'deployed' ? C.peach : C.mauve;
    const sw = st === 'pending' ? 2.2 : 1.4;
    const dash = st === 'rejected' ? ' stroke-dasharray="4 3"' : '';
    const d = c.pts.map((p, i) => `${i ? 'L' : 'M'}${r1(x(p[0]))} ${r1(y(p[1]))}`).join(' ');
    const lp = c.pts[c.pts.length - 1];
    const op = st !== 'pending' && c.round < lastRound - 2 ? ' stroke-opacity="0.45"' : '';
    s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${sw}"${dash}${op}${tip(`Round ${c.round} new model, ${num(c.pts[c.pts.length - 1][0])} updates: ${st === 'pending' ? 'waiting for the gate' : st}\nloss ${lp[1].toFixed(3)} after ${num(lp[0])} updates`)}/>`;
  }
  const key = [['pending', C.orange, 'latest round'], ['deployed', C.peach, 'deployed'], ['rejected', C.mauve, 'not deployed']];
  key.forEach(([k, col, lab], i) => {
    const yy = T + 8 + i * 16;
    s += ln(w - Rm + 10, yy, w - Rm + 28, yy, col, k === 'pending' ? 2.2 : 1.6, k === 'rejected' ? 'stroke-dasharray="4 3"' : '') + tx(w - Rm + 33, yy + 4, lab, { size: 11.5 });
  });
  el.innerHTML = svg(w, h, s);
}

// ------------------------------------------------------------------ (e) stage table
function renderStages(M, now) {
  // Outcome is a short plain phrase; the numbers behind it are in the hover text.
  const el = document.getElementById('stages');
  if (!M.run) { el.innerHTML = ''; return; }
  const rows = [];   // [stage, where, last run (html), took, outcome (html), detail]
  const when = (s) => (s.t1 == null && !s.skip ? '<span class="run"></span>running' : ago(now - (s.t1 ?? s.t0)));
  const dur = (sec) => (sec != null && sec >= 60 ? `${r1(sec / 60)} min` : durFull(sec));
  const bar = (f) => `<div class="bar"><i style="width:${Math.round(Math.min(1, Math.max(0, f)) * 100)}%"></i></div>`;
  const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
  const skipped = (s) => `<span class="skip">skipped: ${esc(s.skip)}</span>`;
  const dl = M.run.deadline_ms || 100;
  if (M.dec.length) {
    const recent = M.dec.filter((d) => d.t > now - 60);
    const all = M.dec.reduce((a, d) => [a[0] + d.n, a[1] + d.late], [0, 0]);
    const p50 = recent.length ? recent.reduce((a, d) => a + d.p50_ms * d.n, 0) / recent.reduce((a, d) => a + d.n, 0) : null;
    const slow = recent.length ? Math.max(...recent.map((d) => d.max_ms ?? d.p99_ms)) : null;
    rows.push(['Student model inference', '4090', ago(now - M.dec[M.dec.length - 1].t), p50 != null ? `${Math.round(p50)} ms` : '–',
      `${pct(1 - all[1] / Math.max(1, all[0]), 1)} on time`,
      `${num(all[0] - all[1])} of ${num(all[0])} model inferences finished within ${dl} ms\nslowest in the last minute: ${slow != null ? `${Math.round(slow)} ms` : '–'}`]);
  }
  const t = M.last.tier;
  if (t) {
    const e = t.end;
    const asks = e ? [e.demos ? plural(e.demos, 'demo') : null, e.labels ? plural(e.labels, 'label') : null].filter(Boolean) : [];
    rows.push(['Pick what to ask', '4090', when(t), dur(e?.seconds ?? (t.t1 - t.t0)),
      !e ? 'choosing' : asks.length ? `asked for ${asks.join(' + ')}` : 'asked for nothing',
      `Round ${t.round}: the uncertainty check chose which states to send to the teacher`]);
  }
  const calls = [...M.calls.values()];
  if (calls.length) {
    const done = calls.filter((c) => c.t1 != null).sort((a, b) => a.t1 - b.t1);
    const lc = done[done.length - 1];
    const durs = done.map((c) => c.t1 - c.t0).sort((a, b) => a - b);
    const waiting = calls.length - done.length;
    rows.push(['Teacher answer', 'L40S', lc ? ago(now - lc.t1) : '–', lc ? dur(lc.t1 - lc.t0) : '–',
      waiting ? `waiting on ${waiting}` : 'answered',
      `median answer ${dur(durs.length ? durs[Math.floor(durs.length / 2)] : null)}\n${num(calls.length)} teacher calls so far`]);
  }
  const tr = M.last.train;
  if (tr) {
    if (tr.skip) rows.push(['Train candidates', '4090', ago(now - tr.t0), '–', skipped(tr), `Round ${tr.round}: ${tr.skipDetail || tr.skip}`]);
    else {
      const steps = tr.start?.steps, p = tr.prog;
      const n = M.stages.filter((s) => s.name === 'train' && !s.skip && s.round === tr.round && s.t1 != null).length;
      rows.push(['Train candidates', '4090', when(tr), dur(tr.t1 == null ? now - tr.t0 : tr.end?.seconds ?? tr.t1 - tr.t0),
        tr.t1 == null ? `training${bar((p?.step || 0) / (steps || 1))}` : `trained ${plural(n, 'candidate')}`,
        `Round ${tr.round}: ${num(p?.step ?? steps ?? 0)} of ${num(steps || 0)} updates on ${tr.end?.pool_states ?? tr.start?.pool_states ?? '?'} labelled states`]);
    }
  }
  const g = M.last.gate;
  if (g) {
    let out, detail;
    if (g.skip) { out = skipped(g); detail = `Round ${g.round}: ${g.skip}`; }
    else if (g.t1 == null) {
      const total = 20 * (g.start?.candidates?.length || 1);
      const done = [...M.eps.values()].filter((x) => x.kind === 'gate' && x.round === g.round && x.t1 != null);
      out = `testing${bar(done.length / total)}`;
      detail = `Round ${g.round}: ${done.length} of ${total} test episodes done, ${done.filter((x) => x.success).length} solved`;
    } else {
      const e = g.end;
      out = e.deployed ? '<b>new model deployed</b>' : 'kept the current model';
      detail = `Round ${g.round}: new models ${(e.results || []).map((c) => `${c.succ}/${c.n}`).join(', ')} vs current ${e.current?.succ}/${e.current?.n ?? 20}\na candidate must beat the current model by ${e.margin ?? 2}`;
    }
    rows.push(['Gate test', '4090', g.skip ? ago(now - g.t0) : when(g), g.skip ? '–' : dur(g.t1 == null ? now - g.t0 : g.end?.seconds ?? g.t1 - g.t0), out, detail]);
  }
  const sw = M.last.swap;
  if (sw) rows.push(['Swap model', '4090', when(sw), sw.end?.ms != null ? `${sw.end.ms} ms` : dur(sw.end?.seconds),
    sw.t1 == null ? 'swapping' : 'new model live', `Round ${sw.round}: the better model replaced the acting one`]);
  const rp = M.last.report;
  if (rp) {
    const done = [...M.eps.values()].filter((x) => x.kind === 'report' && x.round === rp.round && x.t1 != null);
    const total = (M.deploys.find((d) => d.round === rp.round) || {}).succ;
    rows.push(['Report test', '4090', when(rp), dur(rp.t1 == null ? now - rp.t0 : rp.end?.seconds ?? rp.t1 - rp.t0),
      rp.t1 == null ? `testing${bar(done.length / 20)}` : `${total ?? '?'}/40 solved`,
      rp.t1 == null ? `Round ${rp.round}: ${done.length} of 20 report episodes` : `Round ${rp.round}: ${rp.end.succ}/${rp.end.n} on the report test plus ${total != null ? total - rp.end.succ : '?'}/20 on the gate test`]);
  }
  el.innerHTML = '<colgroup><col class="c1"><col class="c2"><col class="c3"><col class="c4"><col class="c5"></colgroup>' +
    '<thead><tr><th>Stage</th><th>Where</th><th>Last run</th><th>Took</th><th>Outcome</th></tr></thead><tbody>' +
    rows.map(([a, b, c, d, e, detail]) => `<tr${tip(detail)}><td>${esc(a)}</td><td class="where">${esc(b)}</td><td>${c}</td><td class="took">${esc(d)}</td><td class="res">${e}</td></tr>`).join('') +
    '</tbody>';
}

// ------------------------------------------------------------------ (f) timeline
function pack(items, maxRows) {
  const ends = [];
  for (const it of items.sort((a, b) => a.t0 - b.t0)) {
    let k = ends.findIndex((e) => e <= it.t0);
    if (k < 0) { k = ends.length < maxRows ? ends.length : ends.indexOf(Math.min(...ends)); }
    ends[k] = Math.max(ends[k] ?? 0, it.t1);
    it.row = k;
  }
  return Math.max(1, ends.length);
}
function renderTimeline(M, now) {
  const el = document.getElementById('timeline');
  document.getElementById('timeline-keys').innerHTML = [
    [C.orange, 'student'], [C.blue, 'teacher'], [C.dorange, 'training'], [C.peach, 'testing'],
    [C.plum, 'model inference over the limit', true]].map(([c, l, dot]) => `<span><i style="background:${c}${dot ? ';border-radius:50%' : ''}"></i>${l}</span>`).join('');
  if (!M.run) { empty(el, 'Waiting for the run to start.'); return; }
  const { w, h } = size(el);
  const G = 128, L = 318, Rm = 46, T = 38, B = 24;   // Rm leaves room for the practice % at the end   // G: machine column, L: start of the plot
  const X = Math.max(M.planned, now - M.t0);
  const x = (t) => L + Math.max(0, t - M.t0) / X * (w - L - Rm);
  const end = (it) => it.t1 ?? now;
  const eps = [...M.eps.values()];
  const student = M.run.machines?.student || 'RTX 4090', teacher = M.run.machines?.teacher || 'L40S';
  const lanes = [
    { label: 'Student practicing', hint: '% solved', group: [student, 'student'], items: eps.filter((e) => e.kind === 'practice'), kind: 'practice', col: C.orange, rows: 1, weight: 2.2 },
    { label: 'Teacher demonstrating', hint: '', items: eps.filter((e) => e.kind === 'demo'), kind: 'demo', col: C.blue, rows: 3 },
    { label: 'Training new models', hint: '', items: M.stages.filter((s) => s.name === 'train' && !s.skip), kind: 'train', col: C.dorange, rows: 1 },
    { label: 'Testing new models', hint: 'tall = solved', items: eps.filter((e) => e.kind === 'gate' || e.kind === 'report'), kind: 'ep', col: C.peach, rows: 1 },
    { label: 'Answering requests', hint: '', group: [teacher, 'teacher'], items: [...M.calls.values()], kind: 'call', col: C.blue, rows: 4 },
  ];
  const decH = Math.max(46, (h - T - B) * 0.24);
  const unitH = (h - T - B - decH - 8) / lanes.reduce((a, l) => a + (l.weight || 1), 0);
  let s = '';
  // rounds: shaded bands with their names on top
  const rounds = [...M.rounds.values()].filter((r) => r.t0 != null).sort((a, b) => a.n - b.n);
  rounds.forEach((r, i) => {
    const x0 = x(r.t0), x1 = x(rounds[i + 1]?.t0 ?? now);
    if (i % 2 === 0) s += rc(x0, T, x1 - x0, h - T - B, C.band);
    const name = `R${r.n}`;
    if (x1 - x0 > 18) s += tx(x0 + 4, T - 24, name, { size: 12.5, fill: C.ink, weight: 600 });
  });
  // a new model goes live
  let lastLab = -1e9;
  for (const d of M.deploys) {
    const xd = x(d.t);
    s += `<path d="M${r1(xd)} ${T - 1} l-4.5 -7 h9 z" fill="${C.orange}"${tip(`Round ${d.round}: a better model went live\nit solved ${d.succ} of the ${d.n} held-out test episodes\n(gate test + report test, not practice)`)}/>`;
    if (xd > lastLab + 6) { s += tx(xd + 7, T - 3, `${d.succ}/${d.n}`, { size: 12, fill: C.ink, weight: 600 }); lastLab = xd + 46; }
  }
  const groupHead = (y, [name, role], mid) => {
    s += ln(0, y, w, y, C.rule, 0.8);
    s += `<text x="0" y="${r1(mid)}" font-size="13.5" fill="${C.ink}" font-weight="700">${esc(name)}<tspan dx="5" font-weight="400" fill="${C.muted}" font-size="12.5">(${esc(role)})</tspan></text>`;
  };
  let y = T;
  lanes.forEach((ln_) => {
    const laneH = unitH * (ln_.weight || 1);
    const y0 = y + 3, lh = laneH - 6;
    if (ln_.kind === 'practice') {
      if (ln_.group) groupHead(y, ln_.group, y0 + lh / 2 + 4.5);
      s += `<text x="${L - 12}" y="${r1(y0 + lh / 2 - 2)}" text-anchor="end" font-size="13" fill="${C.ink}">${esc(ln_.label)}</text>`;
      s += tx(L - 12, y0 + lh / 2 + 13, `line = % solved, last ${PRACTICE_WIN} episodes`, { anchor: 'end', size: 11.5 });
      s += practiceLane(ln_.items, x, y0, lh, now);
      y += laneH;
      return;
    }
    if (ln_.group) groupHead(y, ln_.group, y0 + lh / 2 + 4.5);
    s += `<text x="${L - 12}" y="${r1(y0 + lh / 2 + 4.5)}" text-anchor="end" font-size="13" fill="${C.ink}">${esc(ln_.label)}` +
      (ln_.hint ? `<tspan dx="6" font-size="11.5" fill="${C.muted}">${esc(ln_.hint)}</tspan>` : '') + '</text>';
    let nrows = 1;
    if (ln_.rows > 1) {
      const tmp = ln_.items.map((it) => ({ t0: it.t0, t1: end(it), ref: it }));
      nrows = pack(tmp, ln_.rows);
      tmp.forEach((q) => { q.ref._row = q.row; });
    }
    const sub = lh / nrows;
    for (const it of ln_.items) {
      const xa = x(it.t0), xb = x(end(it));
      if (xb < L) continue;
      const row = ln_.rows > 1 ? (it._row || 0) : 0;
      let yy = y0 + row * sub, hh = sub - (nrows > 1 ? 1.5 : 0), t;
      if (ln_.kind === 'ep') {
        if (it.t1 != null && !it.success) { yy += hh * 0.55; hh *= 0.45; }
        const what = it.kind === 'practice' ? 'Practice' : it.kind === 'gate' ? 'Gate test' : 'Report test';
        t = `${what} episode\n${it.t1 == null ? 'running' : it.success ? 'solved' : 'failed'} in ${dur(end(it) - it.t0)}`;
      } else if (ln_.kind === 'demo') {
        t = `Teacher demo\n${it.t1 == null ? 'running' : it.success ? 'solved, used for training' : 'failed, not used'} after ${dur(end(it) - it.t0)}`;
      } else if (ln_.kind === 'train') {
        t = `Round ${it.round}: training a new model\n${it.t1 == null ? 'running' : `took ${dur(it.end?.seconds ?? it.t1 - it.t0)}`}`;
      } else {
        t = `${it.kind === 'label' ? 'Single-step label' : 'Demo step'} for round ${it.round}\n${it.t1 == null ? `waiting ${dur(now - it.t0)}` : `answered in ${dur(it.t1 - it.t0)}`}`;
      }
      s += rc(xa, yy, Math.max(xb - xa, ln_.kind === 'train' ? 3 : 0.9), hh, ln_.col, (it.t1 == null ? 'fill-opacity="0.55"' : '') + tip(t));
    }
    y += laneH;
  });
  // decision time against the limit
  const decMid = y + 4 + (decH + 4) / 2;
  groupHead(y + 4, [student, 'student'], decMid - 3);
  const dl = M.run.deadline_ms || 100;
  const yTop = y + 12, yBot = y + 4 + decH;
  const lo = 50, hi = 125;
  const yv = (v) => yBot - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo) * (yBot - yTop);
  s += tx(L - 12, decMid - 3, 'Model inference time', { anchor: 'end', size: 13, fill: C.ink });
  s += tx(L - 12, decMid + 12, `slowest per 30 s; dashed = ${dl} ms limit`, { anchor: 'end', size: 11.5 });
  s += ln(L, yv(dl), w - Rm, yv(dl), C.ink, 1, 'stroke-dasharray="4 3"');
  const buckets = new Map();
  for (const d of M.dec) {
    const k = Math.floor((d.t - M.t0) / 30);
    const b = buckets.get(k) || { k, max: 0, n: 0, late: 0 };
    b.max = Math.max(b.max, d.max_ms ?? d.p99_ms); b.n += d.n; b.late += d.late; buckets.set(k, b);
  }
  const bs = [...buckets.values()].sort((a, b) => a.k - b.k);
  if (bs.length) {
    const bx = (b) => x(Math.min(M.t0 + (b.k + 0.5) * 30, now));   // the newest, partial bucket stays at "now"
    const pts = bs.map((b) => `${r1(bx(b))},${r1(yv(b.max))}`).join(' ');
    s += `<polyline points="${pts}" fill="none" stroke="${C.muted}" stroke-width="1"/>`;
    for (const b of bs) {
      const over = b.max > dl;
      const px = bx(b);
      s += `<circle cx="${r1(px)}" cy="${r1(yv(b.max))}" r="${over ? 3 : 1.3}" fill="${over ? C.plum : C.muted}"${tip(`${clock(b.k * 30)} to ${clock(b.k * 30 + 30)}: slowest model inference ${r1(b.max)} ms\n${b.late} of ${b.n} model inferences over the ${dl} ms limit`)}/>`;
    }
    const tot = bs.reduce((a, b) => [a[0] + b.n, a[1] + b.late], [0, 0]);
    s += tx(L + 6, yBot - 2, `${pct(1 - tot[1] / Math.max(1, tot[0]), 1)} of ${num(tot[0])} model inferences on time`, { size: 12, fill: C.ink });
  }
  // time axis, now, and the part of the session still to come
  const axY = h - B;
  s += ln(L, axY, w - Rm, axY, C.ink, 0.8);
  for (let m = 0; m <= X / 60 + 0.01; m += 10) {
    const xm = x(M.t0 + m * 60);
    s += ln(xm, axY, xm, axY + 3, C.ink, 0.8) + tx(xm, axY + 16, hm(m * 60), { anchor: m === 0 ? 'start' : 'middle', size: 12 });
  }
  const xn = x(now);
  const nearEnd = xn > w - Rm - 110;
  s += ln(xn, T - 2, xn, axY, C.ink, 1.3) + tx(nearEnd ? xn - 5 : xn + 5, axY - 5, `now ${clock(now - M.t0)}`, { size: 12, fill: C.ink, weight: 700, anchor: nearEnd ? 'end' : 'start' });
  el.innerHTML = svg(w, h, s);
}

// the student's practice: one tick per try along the bottom, and its rolling success rate above them
const PRACTICE_WIN = 20;
function practiceLane(items, x, y0, lh, now) {
  const rugH = 7, top = y0 + 3, bot = y0 + lh - rugH - 5;
  const yr = (r) => bot - r * (bot - top);
  let s = ln(x(-Infinity), yr(0.5), x(now), yr(0.5), C.grid, 0.8, 'stroke-dasharray="2 3"');
  for (const it of items) {
    const xa = x(it.t0), xb = x(it.t1 ?? now);
    const ok = it.t1 != null && it.success;
    s += rc(xa, y0 + lh - (ok ? rugH : 3), Math.max(xb - xa, 0.9), ok ? rugH : 3, it.t1 == null ? C.peach : ok ? C.orange : C.rule);
  }
  const done = items.filter((e) => e.t1 != null).sort((a, b) => a.t1 - b.t1);
  const pts = [];
  let solved = 0;
  done.forEach((e, i) => {
    solved += e.success ? 1 : 0;
    if (i >= PRACTICE_WIN) solved -= done[i - PRACTICE_WIN].success ? 1 : 0;
    const n = Math.min(i + 1, PRACTICE_WIN);
    if (i >= 4) pts.push({ t: e.t1, r: solved / n, k: solved, n });
  });
  if (pts.length > 1) {
    s += `<polyline points="${pts.map((p) => `${r1(x(p.t))},${r1(yr(p.r))}`).join(' ')}" fill="none" stroke="${C.orange}" stroke-width="2" stroke-linejoin="round"/>`;
    pts.forEach((p, i) => {            // invisible hover strips, one per try
      const xa = x(p.t), xb = i + 1 < pts.length ? x(pts[i + 1].t) : xa + 4;
      s += rc(xa, y0, Math.max(1, xb - xa), lh, 'transparent', tip(`Practice success ${pct(p.r)}\n${p.k} of the last ${p.n} episodes solved\npractice starts only, not the held-out test`));
    });
    // current value just right of the "now" line, level with the line's end, kept inside the lane
    const last = pts[pts.length - 1];
    const yl = Math.min(Math.max(yr(last.r) + 4.5, top + 10), bot + 2);
    s += tx(x(now) + 6, yl, pct(last.r), { size: 12.5, fill: C.ink, weight: 700 });
  }
  return s;
}

// ------------------------------------------------------------------ (c) videos
function videoCaption(M, v) {
  const res = v.success == null ? '' : `<span class="res">${v.success ? 'Solved' : 'Not solved'}</span>`;
  return `Round ${esc(v.round ?? '–')}<span class="gap"></span>${res}`;
}
function renderVideos(M) {
  const vids = M.videos;
  const key = `${S.epoch}|${vids.length}|${S.selected ?? ''}`;
  if (key === S.videoKey) return;
  const newCount = vids.length;
  const pinned = performance.now() - S.pinnedAt < 90000;
  if (!pinned && newCount && (S.selected == null || S.selected < newCount - 1)) S.selected = newCount - 1;
  S.videoKey = `${S.epoch}|${vids.length}|${S.selected ?? ''}`;
  const player = document.getElementById('player');
  document.getElementById('player-empty').hidden = !!newCount;
  const v = vids[S.selected];
  if (v && player.dataset.url !== v.url) { player.dataset.url = v.url; player.src = v.url; player.play().catch(() => {}); }
  document.getElementById('caption').innerHTML = v ? videoCaption(M, v) : '';
  const hist = document.getElementById('history');
  const items = vids.map((x, i) => ({ x, i })).reverse();
  hist.innerHTML = items.map(({ x, i }) => `<button class="thumb${i === S.selected ? ' sel' : ''}" data-i="${i}"${tip(`Round ${x.round ?? '–'}: ${x.success ? 'solved' : 'not solved'}`)}>` +
    `<video src="${esc(x.url)}#t=0.6" preload="metadata" muted playsinline></video>` +
    `<span class="tl"><span><i class="mark ${x.success ? 'ok' : 'fail'}"></i>R${x.round ?? '–'} at S${x.start_id ?? '?'}</span><span class="r">${clock(x.t - M.t0).slice(0, -3)}</span></span></button>`).join('');
}
document.getElementById('history').addEventListener('click', (e) => {
  const b = e.target.closest('.thumb'); if (!b) return;
  S.selected = +b.dataset.i; S.pinnedAt = performance.now(); S.videoKey = ''; S.dirty = true;
});

// ------------------------------------------------------------------ tooltip
const tipEl = document.getElementById('tip');
document.addEventListener('mousemove', (e) => {
  const t = e.target.closest?.('[data-tip]');
  if (!t) { tipEl.hidden = true; return; }
  tipEl.textContent = t.getAttribute('data-tip');
  tipEl.hidden = false;
  const r = tipEl.getBoundingClientRect();
  const x = e.clientX + 14 + r.width > innerWidth ? e.clientX - r.width - 12 : e.clientX + 14;
  const y = e.clientY + 16 + r.height > innerHeight ? e.clientY - r.height - 12 : e.clientY + 16;
  tipEl.style.left = `${x}px`; tipEl.style.top = `${y}px`;
});

// ------------------------------------------------------------------ paint loop
let lastPaint = 0, lastSize = '';
function paint(ts) {
  requestAnimationFrame(paint);
  const sz = `${innerWidth}x${innerHeight}`;
  if (!S.dirty && ts - lastPaint < 1000 && sz === lastSize) return;
  if (ts - lastPaint < 250 && sz === lastSize) return;
  lastPaint = ts; lastSize = sz;
  if (S.dirty || !S.M) { S.M = derive(S.events); S.dirty = false; }
  const M = S.M, now = nowT(M);
  for (const f of [renderHeader, renderSuccess, renderTeacher, renderLoss, renderStages, renderTimeline, renderVideos]) {
    try { f(M, now); } catch (err) { console.error(f.name, err); }
  }
}
// ?once loads the log a single time instead of streaming (for screenshots, or a network that blocks SSE)
if (new URLSearchParams(location.search).has('once')) {
  S.once = true;
  fetch('/api/events?since=0').then((r) => r.json()).then((d) => { S.epoch = d.epoch; S.connected = true; ingest(d.events); });
} else connect();
requestAnimationFrame(paint);
