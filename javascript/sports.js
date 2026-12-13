// sports.js - the "Sports" page: upcoming Premier League fixtures with the soccer model's forecasts.
// Data: Firestore  sports/premier_league  (written by push_sports.py from sports_predictions.json).
// Every chart is drawn here from those numbers (no images).
import { doc, getDoc } from 'firebase/firestore';
import { db, auth, onAuthStateChanged } from './firebase.js';

const BASE = (typeof import.meta !== 'undefined' && import.meta.env?.BASE_URL) || '/';
const OVER_AFTER_MS = 2 * 60 * 60 * 1000;      // a game is "in play" for ~2h after kick-off, then "score pending" until its result arrives
const OUTCOME = {
  'Home Win': { key: 'home', label: 'Home win' },
  'Draw':     { key: 'draw', label: 'Draw' },
  'Away Win': { key: 'away', label: 'Away win' },
};

let cache = null;
let activeDate = 'all';

/* ---------- helpers ---------- */

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (v) => `${Math.round((v ?? 0) * 100)}%`;
const slug = (team) => String(team).toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/&/g, 'and').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

/** Kick-off as epoch ms. Times in the CSV are South African time (SAST, UTC+2). */
function kickoffMs(m) {
  const t = m.time_sast || m.time_uk;
  const ms = Date.parse(`${m.date}T${t || '23:59'}:00+02:00`);
  return Number.isFinite(ms) ? ms : NaN;
}

const dayLabel = (iso) => {
  const d = new Date(`${iso}T12:00:00Z`);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
};
const dayLong = (iso) => {
  const d = new Date(`${iso}T12:00:00Z`);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long', timeZone: 'UTC' });
};

function crest(team) {
  const initials = team.split(/\s+/).map((w) => w[0]).join('').slice(0, 3).toUpperCase();
  return `<span class="crest" data-initials="${esc(initials)}"><img src="${BASE}badges/${slug(team)}.svg" alt="" loading="lazy" decoding="async"></span>`;
}

function whenAuthReady() {
  return new Promise((resolve) => {
    const unsub = onAuthStateChanged(auth, (user) => { unsub(); resolve(user); });
  });
}

async function fetchSports() {
  await whenAuthReady();
  const snap = await getDoc(doc(db, 'sports', 'premier_league'));
  if (!snap.exists()) return null;
  const data = snap.data();
  const generated = data.generated_at?.toDate ? data.generated_at.toDate() : new Date(data.generated_at_iso || Date.now());
  return { ...data, generatedAt: generated };
}


/** Where a game stands: 'ft' (result in), 'void' (postponed), 'live' (kick-off to ~2h after), 'pending' (over, no score yet) or 'soon'. */
function gameState(m) {
  if (m.result) return 'ft';
  if (m.void) return 'void';
  const k = kickoffMs(m), now = Date.now();
  if (now < k) return 'soon';
  return now <= k + OVER_AFTER_MS ? 'live' : 'pending';
}

function scoreMarkup(m) {
  const st = gameState(m);
  if (st === 'ft') {
    const r = m.result;
    return `<div class="score score--ft"><b>${r.home_goals}</b><i>–</i><b>${r.away_goals}</b></div><div class="score__state score__state--ft">Full time</div>`;
  }
  if (st === 'live') return '<div class="score__state score__state--live"><span class="live-dot"></span>In play</div>';
  if (st === 'pending') return '<div class="score__state">Finished · score pending</div>';
  if (st === 'void') return '<div class="score__state score__state--off">Postponed</div>';
  return '';
}

function pickMarkup(m) {
  const o = OUTCOME[m.prediction] || OUTCOME.Draw;
  const verdict = m.result ? (m.correct ? ' ✓' : ' ✗') : '';
  const cls = m.result ? (m.correct ? ' is-right' : ' is-wrong') : '';
  return `<div class="pick pick--${o.key}${cls}" title="Model forecast"><span class="pick__label">${o.label}${verdict}</span><span class="pick__conf">${pct(m.confidence)}</span></div>`;
}

/** The games to show: the whole published batch (5 games), in kick-off order. */
function visibleMatches(data) {
  return (data?.matches || [])
    .filter((m) => m.date && Number.isFinite(kickoffMs(m)))
    .sort((a, b) => kickoffMs(a) - kickoffMs(b))
    .slice(0, 5);                      // a batch is 5 games
}

/* ---------- pieces ---------- */

function probBar(p) {
  const seg = (k, v, label) =>
    `<span class="pbar__seg pbar__seg--${k}" style="flex:${Math.max(v, 0.001)}" title="${label} ${pct(v)}">${v >= 0.11 ? `<b>${pct(v)}</b>` : ''}</span>`;
  return `<div class="pbar" role="img" aria-label="Home ${pct(p.home)}, draw ${pct(p.draw)}, away ${pct(p.away)}">
    ${seg('home', p.home, 'Home win')}${seg('draw', p.draw, 'Draw')}${seg('away', p.away, 'Away win')}
  </div>
  <div class="plegend"><span class="plegend__i plegend__i--home">Home ${pct(p.home)}</span><span class="plegend__i plegend__i--draw">Draw ${pct(p.draw)}</span><span class="plegend__i plegend__i--away">Away ${pct(p.away)}</span></div>`;
}

const FORM_ROWS = [
  { key: 'goals_for',       label: 'Goals scored · avg',     nd: 1, better: 'high' },
  { key: 'goals_against',   label: 'Conceded · avg',   nd: 1, better: 'low'  },
  { key: 'shots_on_target', label: 'On target · avg',  nd: 1, better: 'high' },
  { key: 'shots',           label: 'Shots · avg',            nd: 1, better: 'high' },
  { key: 'possession',      label: 'Possession · avg',       nd: 0, better: 'high', unit: '%' },
  { key: 'points',          label: 'Form points',       nd: 0, better: 'high' },
];

function formCompare(f) {
  const rows = FORM_ROWS.map((r) => {
    const h = f.home?.[r.key] ?? 0, a = f.away?.[r.key] ?? 0;
    const max = Math.max(h, a, 0.0001);
    const hBetter = r.better === 'high' ? h > a : h < a;
    const aBetter = r.better === 'high' ? a > h : a < h;
    const fmt = (v) => `${v.toFixed(r.nd)}${r.unit || ''}`;
    return `<div class="fc__row">
      <span class="fc__v fc__v--l${hBetter ? ' is-better' : ''}">${fmt(h)}</span>
      <span class="fc__bar fc__bar--l"><i style="width:${(h / max) * 100}%" class="${hBetter ? 'is-better' : ''}"></i></span>
      <span class="fc__label">${r.label}</span>
      <span class="fc__bar fc__bar--r"><i style="width:${(a / max) * 100}%" class="${aBetter ? 'is-better' : ''}"></i></span>
      <span class="fc__v fc__v--r${aBetter ? ' is-better' : ''}">${fmt(a)}</span>
    </div>`;
  }).join('');
  return `<div class="fc">${rows}</div>`;
}

const recentChips = (list = []) =>
  `<span class="rec">${list.length ? list.map((r) => `<i class="rec__i rec__i--${r}">${r}</i>`).join('') : '<em>no games yet</em>'}</span>`;

function matchCard(m) {
  const o = OUTCOME[m.prediction] || OUTCOME.Draw;
  const winnerName = o.key === 'home' ? m.home : o.key === 'away' ? m.away : 'Draw';
  const time = m.time_sast ? `${m.time_sast} SAST` : '';
  const risk = { low: 'Low draw risk', moderate: 'Moderate draw risk', high: 'High draw risk' }[m.draw_risk] || '';
  return `<article class="match" data-id="${esc(m.id)}" data-date="${esc(m.date)}">
    <header class="match__meta">
      <span class="match__when"><b>${esc(dayLabel(m.date))}</b>${time ? ` <span class="dot">·</span> ${esc(time)}` : ''}</span>
      <span class="match__wk">Matchweek ${esc(m.week)}</span>
    </header>

    <div class="match__teams">
      <div class="team team--home">${crest(m.home)}<span class="team__name">${esc(m.home)}</span></div>
      <div class="match__mid">${scoreMarkup(m)}${pickMarkup(m)}</div>
      <div class="team team--away">${crest(m.away)}<span class="team__name">${esc(m.away)}</span></div>
    </div>

    ${probBar(m.probabilities)}

    <div class="match__section">
      <h4>Form going in <small>last games, home &amp; away</small></h4>
      <div class="fc__heads"><span>${esc(m.home)}</span><span>${esc(m.away)}</span></div>
      ${formCompare(m.form || {})}
      <div class="rec__row"><span>${recentChips(m.form?.home?.recent)}</span><span class="rec__label">Last ${Math.max(m.form?.home?.recent?.length || 0, m.form?.away?.recent?.length || 0) || 6}</span><span>${recentChips(m.form?.away?.recent)}</span></div>
    </div>

    <footer class="match__foot">
      <span class="chip chip--risk chip--${esc(m.draw_risk)}">${risk}</span>
      ${m.venue ? `<span class="foot__i"><svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 21s7-6.2 7-11.5A7 7 0 0 0 5 9.5C5 14.8 12 21 12 21z"/><circle cx="12" cy="9.5" r="2.4"/></svg>${esc(m.venue)}</span>` : ''}
      ${m.referee ? `<span class="foot__i"><svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="8" r="3.4"/><path d="M5 20c.8-3.6 3.6-5.4 7-5.4s6.2 1.8 7 5.4"/></svg>${esc(m.referee)}</span>` : ''}
    </footer>
  </article>`;
}

/** The three predicted outcomes across all listed games, as one segmented bar + a ranked confidence chart. */
function overview(matches) {
  const n = matches.length;
  const count = { home: 0, draw: 0, away: 0 };
  matches.forEach((m) => { count[(OUTCOME[m.prediction] || OUTCOME.Draw).key] += 1; });
  const avg = matches.reduce((s, m) => s + (m.confidence || 0), 0) / n;
  const played = matches.filter((m) => m.result);
  const right = played.filter((m) => m.correct).length;

  const actual = { home: 0, draw: 0, away: 0 };
  played.forEach((m) => { actual[(OUTCOME[m.result.outcome] || OUTCOME.Draw).key] += 1; });
  const toPlay = n - played.length;

  const seg = (k, v) => (v ? `<span class="pbar__seg pbar__seg--${k}" style="flex:${v}"><b>${v}</b></span>` : '');
  const ranked = [...matches].sort((a, b) => b.confidence - a.confidence);
  const rows = ranked.map((m) => {
    const o = OUTCOME[m.prediction] || OUTCOME.Draw;
    return `<a class="rank__row" href="#match-${esc(m.id)}" data-jump="${esc(m.id)}">
      <span class="rank__teams">${esc(m.home)} <i>v</i> ${esc(m.away)}</span>
      <span class="rank__track"><span class="rank__fill rank__fill--${o.key}" style="width:${(m.confidence || 0) * 100}%"></span></span>
      <span class="rank__val"><b>${pct(m.confidence)}</b> ${o.label}${m.result ? (m.correct ? ' ✓' : ' ✗') : ''}</span>
    </a>`;
  }).join('');

  return `<section class="sp-panel sp-overview">
    <div class="sp-tiles">
      <div class="sp-tile"><span>Played</span><b>${played.length} / ${n}</b></div>
      <div class="sp-tile"><span>${played.length ? 'Called right' : 'Avg. confidence'}</span><b>${played.length ? `${right} / ${played.length}` : pct(avg)}</b></div>
      <div class="sp-tile"><span>Predicted</span><b>${count.home}H ${count.draw}D ${count.away}A</b></div>
    </div>
    <div class="sp-split">
      <h3>Predicted outcomes</h3>
      <div class="pbar pbar--lg">${seg('home', count.home)}${seg('draw', count.draw)}${seg('away', count.away)}</div>
      <div class="plegend"><span class="plegend__i plegend__i--home">Home wins ${count.home}</span><span class="plegend__i plegend__i--draw">Draws ${count.draw}</span><span class="plegend__i plegend__i--away">Away wins ${count.away}</span></div>

      <h3 class="sp-split__next">Actual outcomes</h3>
      <div class="pbar pbar--lg">${played.length
        ? `${seg('home', actual.home)}${seg('draw', actual.draw)}${seg('away', actual.away)}${toPlay ? `<span class="pbar__seg pbar__seg--todo" style="flex:${toPlay}"><b>${toPlay}</b></span>` : ''}`
        : `<span class="pbar__seg pbar__seg--todo" style="flex:1"><b>Waiting for results</b></span>`}</div>
      <div class="plegend"><span class="plegend__i plegend__i--home">Home wins ${actual.home}</span><span class="plegend__i plegend__i--draw">Draws ${actual.draw}</span><span class="plegend__i plegend__i--away">Away wins ${actual.away}</span>${toPlay && played.length ? `<span class="plegend__i plegend__i--todo">To play ${toPlay}</span>` : ''}</div>
    </div>
    <div class="rank">
      <h3>Confidence by game</h3>
      ${rows}
    </div>
  </section>`;
}

function modelFooter(model, generatedAt, lastBatch) {
  if (!model) return '';
  const when = generatedAt ? generatedAt.toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }) : '';
  const bars = (model.comparison || []).map((c) =>
    `<div class="mc__row"><span>${esc(c.name)}</span><span class="mc__track"><i style="width:${(c.accuracy || 0) * 100}%"></i></span><b>${pct(c.accuracy)}</b></div>`).join('');
  const lb = lastBatch && lastBatch.played ? ` · last 5 games: ${lastBatch.correct}/${lastBatch.played} called right` : '';
  return `<details class="sp-model">
    <summary>How the model is doing<span>${esc(model.name)} · ${pct(model.accuracy)} on ${esc(model.test_matches)} unseen matches${esc(lb)}${when ? ` · updated ${esc(when)}` : ''}</span></summary>
    <div class="mc">${bars}</div>
    <p class="sp-note">Trained on ${esc(model.train_matches)} played matches (team form: shots, possession, goals, points). Probabilities come from ${esc(model.probability_model || model.name)}. Research tool, not betting advice.</p>
  </details>`;
}

/* ---------- page ---------- */

function root() {
  return document.getElementById('sports-root') || document.getElementById('view-container');
}

function render(el, data) {
  const all = visibleMatches(data);

  const head = `<header class="page__head sp-head">
    <div><h1 class="page__title">Sports</h1><p class="page__sub">Premier League · ${esc(data?.season || '')} · the next 5 games and the model's forecasts</p></div>
  </header>`;

  if (!all.length) {
    el.innerHTML = `<div class="page sp-page">${head}<div class="sp-empty">${data ? 'No upcoming fixtures right now. Check back after the next model run.' : 'No forecasts published yet.'}</div>${modelFooter(data?.model, data?.generatedAt, data?.last_batch)}</div>`;
    return;
  }

  const dates = [...new Set(all.map((m) => m.date))];
  if (activeDate !== 'all' && !dates.includes(activeDate)) activeDate = 'all';
  const chips = [`<button type="button" class="sp-chip${activeDate === 'all' ? ' is-active' : ''}" data-date="all">All <i>${all.length}</i></button>`]
    .concat(dates.map((d) => `<button type="button" class="sp-chip${activeDate === d ? ' is-active' : ''}" data-date="${esc(d)}">${esc(dayLabel(d))} <i>${all.filter((m) => m.date === d).length}</i></button>`)).join('');

  const shown = activeDate === 'all' ? all : all.filter((m) => m.date === activeDate);
  const groups = dates.filter((d) => shown.some((m) => m.date === d)).map((d) =>
    `<section class="sp-day"><h2 class="sp-day__title">${esc(dayLong(d))}</h2><div class="sp-grid">${shown.filter((m) => m.date === d).map(matchCard).join('')}</div></section>`).join('');

  el.innerHTML = `<div class="page sp-page">${head}
    ${all.every((m) => m.result || m.void) ? '<div class="sp-banner">All games are played. The next 5 games load on the next model run.</div>' : ''}
    ${overview(all)}
    <div class="sp-filter" role="tablist" aria-label="Filter by day">${chips}</div>
    ${groups}
    ${modelFooter(data.model, data.generatedAt, data.last_batch)}
  </div>`;
}


export async function loadSportsPage() {
  const el = root();
  if (!el) return;
  el.innerHTML = '<div class="page sp-page"><div class="sp-empty">Loading fixtures…</div></div>';
  try {
    cache = await fetchSports();
  } catch (err) {
    console.error('[sports] could not load', err);
    el.innerHTML = '<div class="page sp-page"><div class="sp-empty">Could not load the forecasts. Try again in a moment.</div></div>';
    return;
  }
  render(el, cache);
  bindSportsPage(el);
}

/** Click handling: day filter chips, jump from the ranking to a fixture card, badge fallback when an SVG is missing. */
function bindSportsPage(el) {
  if (el.__sportsBound) return;
  el.__sportsBound = true;
  el.addEventListener('click', (e) => {
    const chip = e.target.closest('.sp-chip');
    if (chip) {
      activeDate = chip.dataset.date || 'all';
      render(el, cache);
      return;
    }
    const jump = e.target.closest('[data-jump]');
    if (jump) {
      e.preventDefault();
      const id = jump.dataset.jump;
      const m = (cache?.matches || []).find((x) => x.id === id);
      if (m && activeDate !== 'all' && activeDate !== m.date) { activeDate = 'all'; render(el, cache); }
      const card = [...el.querySelectorAll('.match')].find((c, i) => c.dataset.date === m?.date && c.querySelector('.team__name')?.textContent === m.home);
      card?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      card?.classList.add('is-flash');
      setTimeout(() => card?.classList.remove('is-flash'), 1400);
    }
  });
  // a badge that has not been imported yet falls back to the team's initials
  el.addEventListener('error', (e) => {
    const img = e.target;
    if (img?.tagName === 'IMG' && img.parentElement?.classList.contains('crest')) {
      img.parentElement.classList.add('crest--none');
      img.remove();
    }
  }, true);
}

export function disposeSportsPage() {
  cache = null;
}