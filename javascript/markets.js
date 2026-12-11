import { MARKETS, decimalsOf, fetchLatestPredictions, formatLong, subscribeLiveHourly, subscribeLiveFifteen } from './predictions.js';
import { zoneKey, zoneRgb } from './zones.js';

const STORAGE_KEY = 'molina:market';
const DEFAULT_SYMBOL = 'XAUUSD';

const DESCRIPTIONS = {
  SPX: 'S&P 500 index',
  NDX: 'NASDAQ index',
  DJI: 'Dow Jones Industrial Average',
  XAUUSD: 'Gold spot / US dollar',
  EURUSD: 'Euro / US dollar',
  USDCAD: 'US dollar / Canadian dollar',
  USDCHF: 'US dollar / Swiss franc',
  BTCUSD: 'Bitcoin / US dollar',
};

const SIGNAL_META = {
  'BOS Bull':       { tone: 'up',      arrow: '▲', description: 'Bullish break of structure' },
  'BOS Bear':       { tone: 'down',    arrow: '▼', description: 'Bearish break of structure' },
  'CHoCH':          { tone: 'neutral', arrow: '◆', description: 'Change of character — structure flipped' },
  'Bull FVG':       { tone: 'up',      arrow: '▲', description: 'Bullish fair value gap' },
  'Bear FVG':       { tone: 'down',    arrow: '▼', description: 'Bearish fair value gap' },
  'Bull IFVG':      { tone: 'up',      arrow: '▲', description: 'Bullish inverse fair value gap' },
  'Bear IFVG':      { tone: 'down',    arrow: '▼', description: 'Bearish inverse fair value gap' },
  'Bull Breaker':   { tone: 'up',      arrow: '▲', description: 'Bullish breaker block' },
  'Bear Breaker':   { tone: 'down',    arrow: '▼', description: 'Bearish breaker block' },
  'Bull OB':        { tone: 'up',      arrow: '▲', description: 'Bullish order block' },
  'Bear OB':        { tone: 'down',    arrow: '▼', description: 'Bearish order block' },
  'Sweep High':     { tone: 'down',    arrow: '▼', description: 'Buy-side liquidity swept above a recent high' },
  'Sweep Low':      { tone: 'up',      arrow: '▲', description: 'Sell-side liquidity swept below a recent low' },
  'Liquidity Sweep':{ tone: 'neutral', arrow: '◆', description: 'Liquidity taken at recent extreme' },
};

const LEVEL_PREFIX = {}; // no currency symbol on trade-setup prices

const isSymbol = (s) => MARKETS.some((m) => m.symbol === s);

/* ---------- Which market is open ---------- */

export function selectMarket(symbol) {
  if (isSymbol(symbol)) sessionStorage.setItem(STORAGE_KEY, symbol);
}

export function selectedSymbol() {
  const fromState = history.state?.symbol;
  if (isSymbol(fromState)) return fromState;
  const stored = sessionStorage.getItem(STORAGE_KEY);
  return isSymbol(stored) ? stored : DEFAULT_SYMBOL;
}

/* ---------- Small helpers ---------- */

const $ = (id) => document.getElementById(id);

function setText(id, text) {
  const el = $(id);
  if (el) el.textContent = text;
}

// price text: decimals follow the market on screen (FX pairs 5, the rest 2) unless given
const fmt = (n, dp) => {
  const d = dp ?? decimalsOf(currentSymbol ?? selectedSymbol());
  return n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
};

const isFx = (symbol) => MARKETS.find((m) => m.symbol === symbol)?.type === 'FX' && decimalsOf(symbol) === 5;

const level = (symbol, n) => (n === null ? '—' : `${LEVEL_PREFIX[symbol] || ''}${fmt(n)}`);

const distance = (symbol, n) =>
  n === null ? '—'
    : isFx(symbol) ? `${(n / 0.0001).toFixed(1)} pips`
    : LEVEL_PREFIX[symbol] ? `${LEVEL_PREFIX[symbol]}${fmt(n)}` : `${fmt(n)} pts`;

const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];

function formatCandleLabel(c, timeframe) {
  if (timeframe === '1H' || timeframe === '15m') {
    const d = new Date(c.time);
    if (isNaN(d.getTime())) return c.time || '';
    const mins = timeframe === '15m' ? String(d.getUTCMinutes()).padStart(2, '0') : '00';
    return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()} ${String(d.getUTCHours()).padStart(2, '0')}:${mins}`;
  }
  if (!c.date) return '';
  const [, mo, day] = c.date.split('-').map(Number);
  return `${MONTHS[(mo || 1) - 1]} ${day}`;
}

/* ---------- Header ---------- */

const TF_LABEL = { '1D': 'Daily', '1H': 'Hourly', '15m': '15 minute' };

/** "Gold spot / US dollar · Hourly": the second word follows the timeframe tab. */
function paintSubtitle(symbol) {
  const sym = symbol ?? currentSymbol ?? selectedSymbol();
  setText('mk-sub', `${DESCRIPTIONS[sym]} · ${TF_LABEL[currentTimeframe] ?? 'Daily'}`);
}

/**
 * Latest price + change since the last daily close, from the live hourly feed.
 * Only used once the live feed has moved on to a trading day AFTER the last daily close (e.g. Monday's
 * hours while the stored close is Friday's); otherwise the stored daily close / change are shown.
 */
export function liveHeaderPrice(m, live) {
  const candles = live?.candles;
  if (!m || !candles?.length || !Number.isFinite(m.close) || !m.closeDate) return null;
  const last = candles.reduce((a, c) => (toMs(c.time) > toMs(a.time) ? c : a), candles[0]);
  const ms = toMs(last.time);
  if (!Number.isFinite(ms) || !Number.isFinite(last.close) || last.close <= 0) return null;
  if (tradingDay(ms, m.weekends) <= m.closeDate) return null;
  const change = (last.close / m.close - 1) * 100;
  const v = Math.round(change * 100) / 100;
  return { price: fmt(last.close, m.decimals ?? decimalsOf(m.symbol)), change, changeText: `${v < 0 ? '-' : '+'}${Math.abs(v).toFixed(2)}%` };
}

function paintHeader(symbol, m) {
  setText('mk-symbol', symbol);
  paintSubtitle(symbol);
  const lv = liveHeaderPrice(m, freshestLive());
  const shown = lv ?? (m ? { price: m.price, change: m.change, changeText: m.changeText } : null);
  setText('mk-price', shown ? shown.price : '—');
  const priceEl = $('mk-price');
  if (priceEl) priceEl.title = lv ? 'Latest hourly price · change since the last daily close' : 'Last daily close';

  const delta = $('mk-delta');
  if (!delta) return;
  if (shown && shown.change !== null && shown.change !== undefined) {
    const up = shown.change >= 0;
    const tone = Math.abs(shown.change) < 0.1 ? 'flat' : up ? 'up' : 'down';
    delta.className = `delta ${tone}`;
    delta.textContent = `${up ? '▲' : '▼'} ${shown.changeText}`;
  } else {
    delta.className = 'delta';
    delta.textContent = '';
  }
}

/* ---------- Prediction card ---------- */

const TAG_CLASS = { up: 'tag--up', down: 'tag--down', flat: 'tag--flat', none: 'tag--neutral' };
const ICON = { up: '▲', down: '▼', flat: '◆', none: '–' };

function paintPrediction(symbol, m, live) {
  const dir = m?.dir ?? 'none';
  const has = Boolean(m?.hasForecast);
  const confidence = has ? m.confidence : null;

  const icon = $('pred-icon');
  if (icon) {
    icon.textContent = ICON[dir];
    icon.className = `prediction__icon prediction__icon--${dir}`;
  }

  setText(
    'pred-title',
    has
      ? `${symbol} — Predicted ${m.direction.label} with ${confidence ?? '—'}% confidence`
      : `${symbol} — No forecast yet`
  );

  const conviction = m?.trade?.conviction;
  setText(
    'pred-sub',
    has
      ? `Forecast for ${formatLong(m.forecastDay ?? live.forecastDay)} · daily model${conviction ? ` · ${conviction} conviction` : ''}`
      : 'Waiting for the next daily run'
  );
  paintSession(m, has);

  const tag = $('pred-tag');
  if (tag) {
    tag.className = `tag ${TAG_CLASS[dir]}`;
    tag.textContent = has
      ? `${m.direction.arrow} ${m.direction.label}`
      : 'NO FORECAST';
  }

  setText('pred-conf', confidence === null ? '—' : `${confidence}%`);

  const bar = $('pred-conf-bar');
  if (bar) bar.style.width = `${confidence ?? 0}%`;

  const probs = $('pred-probs');

  if (probs) {
    const probabilities = m?.probabilities;

    if (has && probabilities) {
      const outcomes = [
        { key: 'up',            label: 'UP',            arrow: '▲', value: probabilities.up,            className: 'up'   },
        { key: 'down',          label: 'DOWN',          arrow: '▼', value: probabilities.down,          className: 'down' },
        { key: 'consolidation', label: 'CONSOLIDATION', arrow: '◆', value: probabilities.consolidation, className: 'flat' },
      ];

      probs.innerHTML = outcomes.map(outcome => {
        const value = outcome.value;
        const percentage = value ?? 0;

        return `
          <li>
            <span class="probs__label ${outcome.className}">
              ${outcome.arrow} ${outcome.label}
            </span>
            <div class="bar">
              <div class="bar__fill bar__fill--${outcome.className}" style="width:${percentage}%"></div>
            </div>
            <span class="probs__val">${value === null ? '—' : `${value}%`}</span>
          </li>
        `;
      }).join('');
    } else {
      probs.innerHTML = '';
    }
  }
}

/* ---------- Which forecast of the day is showing ----------
   One row at the top of the prediction card: every forecast made today as a small chip, the one on screen drawn
   as the full tag (session name + its open time in SAST). Styles: session-badge.css. */
const TL_ICON = { UP: '▲', DOWN: '▼', CONSOLIDATION: '◆' };

// Where each session opens (local wall-clock in that city); shown to the viewer in SAST. Asia = the 03:17 SAST
// daily run and the evening update = 20:00 SAST are already SAST times.
const SESSION_OPEN = {
  london:  { tz: 'Europe/London',    h: 8, m: 0 },
  fxny:    { tz: 'America/New_York', h: 8, m: 0 },
  gold:    { tz: 'America/New_York', h: 8, m: 20 },
  newyork: { tz: 'America/New_York', h: 9, m: 30 },
};
const SESSION_FIXED = { dawn: '03:17', evening: '20:00' };
const SAST = 'Africa/Johannesburg';

/** "10:00" for the London open etc., in SAST, for the day of `ref` (follows each city's own daylight saving). */
function openTimeSast(key, ref) {
  if (SESSION_FIXED[key]) return SESSION_FIXED[key];
  const o = SESSION_OPEN[key];
  if (!o) return '';
  try {
    const day = (ref instanceof Date ? ref : new Date());
    const parts = Object.fromEntries(new Intl.DateTimeFormat('en-CA', { timeZone: o.tz, year: 'numeric', month: '2-digit', day: '2-digit' })
      .formatToParts(day).map((x) => [x.type, x.value]));
    const guess = Date.UTC(+parts.year, +parts.month - 1, +parts.day, o.h, o.m);
    const wall = Object.fromEntries(new Intl.DateTimeFormat('en-GB', { timeZone: o.tz, hourCycle: 'h23', year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: 'numeric' })
      .formatToParts(new Date(guess)).map((x) => [x.type, x.value]));
    const offset = Date.UTC(+wall.year, +wall.month - 1, +wall.day, +wall.hour, +wall.minute) - guess;

    // Actual UTC instant of the city's open
    const openUtc = guess - offset;

    // Subtract 1 hour
    return new Intl.DateTimeFormat('en-GB', { timeZone: SAST, hour: '2-digit', minute: '2-digit', hourCycle: 'h23' })
      .format(new Date(openUtc - 60 * 60 * 1000));
  } catch { return ''; }
}
function paintSession(m, has) {
  const card = $('pred-title')?.closest('.prediction');
  if (!card) return;
  let el = $('pred-session');
  if (!has || !m?.slot) {
    if (el) el.hidden = true;
    return;
  }
  if (!el) {
    el = document.createElement('div');
    el.id = 'pred-session';
    el.className = 'session';
    card.insertBefore(el, card.firstChild);
  }
  el.hidden = false;

  const cur = m.slot;
  const steps = (m.timeline && m.timeline.length ? m.timeline : [{ slot: cur.key, label: cur.label, short: cur.label, bias: null, confidence: null, at: cur.at }]);
  const pct = (t) => (t.confidence !== null && t.confidence !== undefined ? ` ${t.confidence}%` : '');
  const chips = steps.map((t) => {
    const on = t.slot === cur.key;
    const time = openTimeSast(t.slot, t.at ?? cur.at);
    const bias = `${TL_ICON[t.bias] ?? ''}<span class="session__pct">${pct(t)}</span>`;
    const title = `${t.label}${time ? ` · ${time} SAST` : ''}`;
    return on
      ? `<li class="session__step is-current" data-slot="${t.slot}" aria-current="true" title="${title}">` +
          `<i class="session__dot" aria-hidden="true"></i><span class="session__name">${t.label}</span>` +
          `${time ? `<span class="session__at">${time} SAST</span>` : ''}<span class="session__bias">${bias}</span></li>`
      : `<li class="session__step" data-slot="${t.slot}" title="${title}">` +
          `<i class="session__dot" aria-hidden="true"></i><span class="session__name">${t.short}</span>` +
          `<span class="session__bias">${bias}</span></li>`;
  }).join('');

  const note = cur.key === 'dawn' ? '' : cur.refined
    ? 'Re-read with the price action since the earlier forecast'
    : 'Direction unchanged, levels refreshed';

  const p = cur.previous;
  let since = '';
  if (p) {
    const mv = typeof p.movePct === 'number' ? `${p.movePct > 0 ? '+' : ''}${p.movePct.toFixed(2)}%` : null;
    // the trade part is the live status of the trade in the Trade setup card (syncSessionTrade), never a second opinion
    since = `<p class="session__since">Since the last forecast: price ${mv ?? '—'}` +
            `${p.onTrack === null || p.onTrack === undefined ? '' : p.onTrack ? ', on track' : ', against it'}<span id="session-trade"></span></p>`;
  }

  el.innerHTML =
    `<ol class="session__steps" aria-label="Forecasts today">${chips}</ol>` +
    `${note ? `<p class="session__since">${note}</p>` : ''}${since}`;
  syncSessionTrade();

  // phones scroll the chips sideways: bring the one on screen into view (the page itself is not scrolled)
  const strip = el.querySelector('.session__steps');
  const on = strip?.querySelector('.is-current');
  if (strip && on) strip.scrollLeft = Math.max(0, on.offsetLeft + on.offsetWidth - strip.clientWidth + 4);   // only scrolls when the tag would be cut off
}

/* ---------- Risk / reward calculator (modal) ---------- */
// The lot size is a PERCENT of the market's current price (0.01 lot = 1% of the price):
//   position value = price x lot ;  risk = lot x stop points ;  reward = lot x target points.

const CALC_KEY = 'mk_rr_calc_v2';
let calcTrade = null;
let calcSymbol = null;
const calcStore = (() => {
  try { return JSON.parse(localStorage.getItem(CALC_KEY)) || {}; } catch { return {}; }
})();
function calcSave() { try { localStorage.setItem(CALC_KEY, JSON.stringify(calcStore)); } catch { /* storage unavailable */ } }
function calcLots(symbol) {
  const l = calcStore[symbol];
  if (!Array.isArray(l) || !l.length) calcStore[symbol] = [0.01];
  return calcStore[symbol];
}
// Broker-style contract specs (Exness-type defaults, kept here so no extra script is needed). VERIFY in MT5:
// Market Watch > right-click symbol > Specification. Edit a number here and the calculator follows.
//   unit      = what 1.00 lot is, shown to the user
//   perPoint  = account-currency (USD) P&L of a 1.00 lot for a 1.00 move in price
//   fxQuote   = 'usd' quote is USD already; 'divide' quote is CAD/CHF so USD = quote amount / price
const INSTRUMENT_CONFIG = {
  SPX:    { type: 'index',     unit: '1.00 lot = $1 per point',   contract: 1 },
  NDX:    { type: 'index',     unit: '1.00 lot = $1 per point',   contract: 1 },
  DJI:    { type: 'index',     unit: '1.00 lot = $1 per point',   contract: 1 },
  XAUUSD: { type: 'commodity', unit: '1.00 lot = 100 oz',         contract: 100 },
  BTCUSD: { type: 'crypto',    unit: '1.00 lot = 1 BTC',          contract: 1 },
  EURUSD: { type: 'forex',     unit: '1.00 lot = 100,000 units',  contract: 100000, fxQuote: 'usd' },
  USDCAD: { type: 'forex',     unit: '1.00 lot = 100,000 units',  contract: 100000, fxQuote: 'divide' },
  USDCHF: { type: 'forex',     unit: '1.00 lot = 100,000 units',  contract: 100000, fxQuote: 'divide' },
};
function calcSpec(symbol) {
  const fx = MARKETS.find((m) => m.symbol === symbol)?.type === 'FX';
  return INSTRUMENT_CONFIG[symbol] || { type: fx ? 'forex' : 'index', unit: '1.00 lot = $1 per point', contract: fx ? 100000 : 1, fxQuote: fx ? 'usd' : undefined };
}
// mode 'spec' = broker contract; 'pct' = simple model where a lot is a percent of the price
const calcMode = () => (calcStore.__mode === 'pct' ? 'pct' : 'spec');
function calcAmount(symbol, lot, pts, price, mode) {
  if (mode === 'pct') return lot * pts;
  const sp = calcSpec(symbol);
  const v = lot * sp.contract * pts;
  return sp.fxQuote === 'divide' && price > 0 ? v / price : v;
}

const calcNum = (v) => { const n = parseFloat(String(v).replace(',', '.')); return Number.isFinite(n) && n > 0 ? n : 0; };
const usd = (n) => `$${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 4 })}`;

function ensureCalcStyle() {
  if (!$('rr-calc-style')) {
    const st = document.createElement('style');
    st.id = 'rr-calc-style';
    st.textContent = `
      .rrc-open{display:flex;align-items:center;justify-content:center;gap:9px;width:max-content;max-width:100%;height:42px;margin:22px auto 0;padding:0 22px;border:0;border-radius:8px;background:var(--accent,#c8ff00);color:var(--on-accent,#03080a);font:inherit;font-size:15px;font-weight:600;cursor:pointer;transition:background .15s,transform .1s}
      .rrc-open:hover{background:var(--accent-hover,#d4ff70)}
      .rrc-open:active{transform:translateY(1px)}
      .rrc-open:focus-visible,.rrc__x:focus-visible,.rrc__add:focus-visible,.rrc__lot input:focus-visible{outline:2px solid var(--accent-soft,#c8ff00);outline-offset:2px}
      dialog#rr-calc{width:min(460px,calc(100vw - 24px));max-height:90vh;margin:auto;padding:0;overflow:auto;border:1px solid var(--border,#1a2124);border-radius:14px;background:var(--bg-card,#080d0f);color:var(--text,#fcfcfe);box-shadow:0 24px 60px rgba(0,0,0,.55)}
      dialog#rr-calc::backdrop{background:rgba(5,8,18,.72);backdrop-filter:blur(2px)}
      dialog#rr-calc *{box-sizing:border-box}
      html:has(dialog#rr-calc[open]),body:has(dialog#rr-calc[open]){overflow:hidden}
      dialog#rr-calc{overscroll-behavior:contain}
      .rrc__head{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:18px 22px;border-bottom:1px solid var(--border,#1a2124)}
      .rrc__head h2{margin:0;font-size:17px;font-weight:600}
      .rrc__head p{margin:2px 0 0;font-size:12px;color:var(--text-muted,#8a8d91)}
      .rrc__x{display:grid;place-items:center;flex-shrink:0;width:34px;height:34px;border:1px solid var(--border,#1a2124);border-radius:8px;background:transparent;color:var(--text-light,#b4b6b9);font-size:20px;line-height:1;cursor:pointer;transition:background .15s,color .15s}
      .rrc__x:hover{background:var(--bg-hover,#0f1619);color:var(--text,#fcfcfe)}
      .rrc__body{padding:18px 22px 22px}
      .rrc__mode{display:flex;gap:4px;margin-bottom:12px;padding:3px;border:1px solid var(--border,#1a2124);border-radius:9px;background:var(--bg,#03080a)}
      .rrc__seg{flex:1;height:30px;border:0;border-radius:6px;background:transparent;color:var(--text-muted,#8a8d91);font:inherit;font-size:13px;font-weight:600;cursor:pointer}
      .rrc__seg[aria-pressed="true"]{background:var(--accent,#c8ff00);color:var(--on-accent,#03080a)}
      .rrc__hint{margin:0 0 14px;font-size:13px;line-height:1.45;color:var(--text-light,#b4b6b9)}
      .rrc__pos{margin-bottom:12px;padding:14px;border:1px solid var(--border,#1a2124);border-radius:10px;background:var(--bg-inset,#0c1214)}
      .rrc__lot{display:flex;align-items:center;justify-content:space-between;gap:10px}
      .rrc__name{display:flex;align-items:center;gap:10px;font-size:14px;font-weight:600}
      .rrc__badge{display:grid;place-items:center;width:22px;height:22px;border-radius:6px;background:var(--accent,#c8ff00);color:var(--on-accent,#03080a);font-size:12px}
      .rrc__field{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--text-muted,#8a8d91)}
      .rrc__lot input{width:92px;height:34px;padding:0 10px;border:1px solid var(--border,#1a2124);border-radius:8px;background:var(--bg,#03080a);color:var(--text,#fcfcfe);font:inherit;font-size:15px;font-weight:600;text-align:right}
      .rrc__lot input:focus{border-color:var(--accent,#c8ff00);outline:none}
      .rrc__rm{display:grid;place-items:center;width:28px;height:28px;border:0;border-radius:6px;background:transparent;color:var(--text-muted,#8a8d91);font-size:18px;line-height:1;cursor:pointer}
      .rrc__rm:hover{background:var(--down-bg,rgba(239,68,68,.12));color:var(--down,#ef4444)}
      .rrc__calc{display:grid;grid-template-columns:1fr auto;gap:6px 12px;margin-top:12px;padding-top:12px;border-top:1px solid var(--border,#1a2124);font-size:13px;color:var(--text-light,#b4b6b9)}
      .rrc__calc span:nth-child(even){text-align:right;font-weight:600;font-family:'Space Mono',monospace;color:var(--text,#fcfcfe)}
      .rrc__add{display:flex;align-items:center;justify-content:center;gap:8px;width:100%;height:40px;margin-bottom:18px;border:1px dashed var(--border,#2a3235);border-radius:8px;background:transparent;color:var(--accent-soft,#c8ff00);font:inherit;font-size:14px;font-weight:600;cursor:pointer;transition:background .15s,border-color .15s}
      .rrc__add:hover{border-color:var(--accent,#c8ff00);background:rgba(200,255,0,.08)}
      .rrc__tiles{display:grid;grid-template-columns:1fr 1fr;gap:10px}
      .rrc__tile{padding:12px 14px;border:1px solid;border-radius:10px}
      .rrc__tile small{display:block;font-size:12px;color:var(--text-light,#b4b6b9)}
      .rrc__tile strong{display:block;margin-top:4px;font-size:20px;font-weight:700;font-family:'Space Mono',monospace;overflow-wrap:anywhere}
      .rrc__tile--risk{background:var(--down-bg,rgba(239,68,68,.12));border-color:var(--down-border,rgba(239,68,68,.4))}
      .rrc__tile--risk strong{color:var(--down,#ef4444)}
      .rrc__tile--reward{background:var(--up-bg,rgba(34,197,94,.12));border-color:var(--up-border,rgba(34,197,94,.35))}
      .rrc__tile--reward strong{color:var(--up,#22c55e)}
      .rrc__sum{display:flex;align-items:baseline;justify-content:space-between;margin:14px 0 0;font-size:14px;color:var(--text-light,#b4b6b9)}
      .rrc__sum strong{font-size:18px;color:var(--text,#fcfcfe)}
      .rrc__bar{display:flex;gap:4px;height:8px;margin:10px 0 0}
      .rrc__bar i{min-width:6px;border-radius:999px}
      .rrc__bar i:first-child{background:var(--down,#ef4444)}
      .rrc__bar i:last-child{background:var(--up,#22c55e)}
      .rrc__note{margin:14px 0 0;font-size:11px;line-height:1.5;color:var(--text-muted,#8a8d91)}`;
    document.head.appendChild(st);
  }
}

function ensureCalcModal() {
  let dlg = $('rr-calc');
  if (dlg) return dlg;
  ensureCalcStyle();
  dlg = document.createElement('dialog');
  dlg.id = 'rr-calc';
  dlg.innerHTML = `
    <div class="rrc__head">
      <div><h2>Position calculator</h2><p id="rrc-sub"></p></div>
      <button type="button" class="rrc__x" id="rrc-close" aria-label="Close">×</button>
    </div>
    <div class="rrc__body">
      <div class="rrc__mode" role="group" aria-label="Calculation model">
        <button type="button" data-mode="spec" class="rrc__seg">Broker contract</button>
        <button type="button" data-mode="pct" class="rrc__seg">% of price</button>
      </div>
      <p class="rrc__hint" id="rrc-hint"></p>
      <div id="rrc-list"></div>
      <button type="button" class="rrc__add" id="rrc-add"><span aria-hidden="true">+</span> Add position</button>
      <div class="rrc__tiles">
        <div class="rrc__tile rrc__tile--risk"><small>Total risk</small><strong id="rrc-tot-risk">—</strong></div>
        <div class="rrc__tile rrc__tile--reward"><small>Total reward</small><strong id="rrc-tot-reward">—</strong></div>
      </div>
      <div class="rrc__bar" id="rrc-bar"><i style="flex:1"></i><i style="flex:1"></i></div>
      <p class="rrc__sum"><span>Risk-to-reward</span><strong id="rrc-tot-rr">—</strong></p>
      <p class="rrc__sum"><span>Total lots</span><strong id="rrc-tot-lots">—</strong></p>
      <p class="rrc__note" id="rrc-note"></p>
    </div>`;
  document.body.appendChild(dlg);

  dlg.addEventListener('click', (e) => {
    if (e.target === dlg || e.target.id === 'rrc-close') { dlg.close(); return; }   // backdrop / ×
    const seg = e.target.closest('[data-mode]');
    if (seg) { calcStore.__mode = seg.dataset.mode; calcSave(); calcUpdate(); return; }
    const lots = calcLots(calcSymbol);
    if (e.target.id === 'rrc-add') { lots.push(0.01); calcSave(); calcRender(); }
    const rm = e.target.closest('[data-rm]');
    if (rm) { lots.splice(+rm.dataset.rm, 1); calcSave(); calcRender(); }
  });
  dlg.addEventListener('input', (e) => {
    if (e.target.dataset.lot === undefined) return;
    calcLots(calcSymbol)[+e.target.dataset.lot] = calcNum(e.target.value);
    calcSave(); calcUpdate();
  });
  return dlg;
}

function ensureCalcButton() {
  ensureCalcStyle();                                       // style the button before the modal is ever opened
  if ($('rrc-open')) return;
  const card = document.querySelector('.card.setup');
  if (!card) return;
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.id = 'rrc-open';
  btn.className = 'rrc-open';
  btn.innerHTML = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5" y="2.5" width="14" height="19" rx="2"/><line x1="8.5" y1="7" x2="15.5" y2="7"/><line x1="8.5" y1="12" x2="8.5" y2="12"/><line x1="12" y1="12" x2="12" y2="12"/><line x1="15.5" y1="12" x2="15.5" y2="12"/><line x1="8.5" y1="16.5" x2="8.5" y2="16.5"/><line x1="12" y1="16.5" x2="12" y2="16.5"/><line x1="15.5" y1="16.5" x2="15.5" y2="16.5"/></svg>Position calculator';
  btn.addEventListener('click', () => {
    const dlg = ensureCalcModal();
    calcRender();
    if (!dlg.open) dlg.showModal();
  });
  card.appendChild(btn);                                   // very bottom of the Trade setup card
}

function calcRender() {
  const dlg = $('rr-calc');
  if (!dlg || !calcSymbol) return;
  $('rrc-list').innerHTML = calcLots(calcSymbol).map((lot, i, all) => `
    <div class="rrc__pos">
      <div class="rrc__lot"><span class="rrc__name"><span class="rrc__badge">${i + 1}</span>Entry ${i + 1}</span>
        <span class="rrc__field"><input data-lot="${i}" inputmode="decimal" value="${lot || ''}" placeholder="0.01" aria-label="Lot size for entry ${i + 1}"> lots
        ${all.length > 1 ? `<button type="button" class="rrc__rm" data-rm="${i}" aria-label="Remove entry ${i + 1}">×</button>` : ''}</span></div>
      <div class="rrc__calc" data-pos="${i}"></div>
    </div>`).join('');
  calcUpdate();
}

function calcUpdate() {
  const dlg = $('rr-calc');
  if (!dlg || !calcSymbol) return;
  const t = calcTrade;
  const entry = Number(t?.entry), riskPts = Number(t?.risk), rewardPts = Number(t?.reward);
  const ok = t && Number.isFinite(entry) && entry > 0 && riskPts > 0 && Number.isFinite(rewardPts) && rewardPts >= 0;
  const live = parseFloat(String($('mk-price')?.textContent ?? '').replace(/,/g, ''));
  const price = Number.isFinite(live) && live > 0 ? live : entry;           // the market's current price
  const mode = calcMode();
  let totLots = 0, totRisk = 0, totReward = 0;
  calcLots(calcSymbol).forEach((lot, i) => {
    const box = dlg.querySelector(`[data-pos="${i}"]`);
    if (!box) return;
    if (!ok) { box.innerHTML = '<span>No active trade setup</span><span>—</span>'; return; }
    const risk = calcAmount(calcSymbol, lot, riskPts, price, mode);
    const reward = calcAmount(calcSymbol, lot, rewardPts, price, mode);
    const first = mode === 'pct'
      ? `<span>${lot || 0} lot of ${fmt(price)}</span><span>${usd(price * lot)}</span>`
      : `<span>Exposure (${lot || 0} lot)</span><span>${usd(lot * calcSpec(calcSymbol).contract * (calcSpec(calcSymbol).fxQuote === 'divide' ? 1 : price))}</span>`;
    totLots += lot; totRisk += risk; totReward += reward;
    box.innerHTML = `${first}
      <span>Risk (${distance(calcSymbol, riskPts)})</span><span class="rrc__loss">${usd(risk)}</span>
      <span>Reward (${distance(calcSymbol, rewardPts)})</span><span class="rrc__win">${usd(reward)}</span>`;
  });
  $('rrc-tot-lots').textContent = ok ? String(+totLots.toFixed(4)) : '—';
  $('rrc-tot-risk').textContent = ok ? usd(totRisk) : '—';
  $('rrc-tot-reward').textContent = ok ? usd(totReward) : '—';
  $('rrc-tot-rr').textContent = ok && totRisk > 0 ? `1 : ${(totReward / totRisk).toFixed(2)}` : '—';
  const bar = $('rrc-bar');
  if (bar) { bar.children[0].style.flex = '1'; bar.children[1].style.flex = ok && totRisk > 0 ? String(totReward / totRisk) : '1'; }
  dlg.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
  $('rrc-hint').textContent = mode === 'pct'
    ? 'Add each position and enter its lot size. A lot is a percent of the price: 0.01 = 1%.'
    : `Add each position and enter its lot size. ${calcSpec(calcSymbol).unit}.`;
  $('rrc-note').textContent = (mode === 'pct'
    ? 'Risk = lot × stop-loss points; reward = lot × take-profit points.'
    : `Risk = lots × contract size × stop distance${calcSpec(calcSymbol).fxQuote === 'divide' ? ', converted from the quote currency to USD at the current price' : ''}.`)
    + ' USD estimates only: no spread, commission or swap. Check the contract values against your broker.';
  $('rrc-sub').textContent = `${calcSymbol}${t?.action ? ' · ' + t.action : ''}`;
}

function paintCalc(symbol, t) {
  ensureCalcButton();
  const changed = calcSymbol !== symbol;
  calcSymbol = symbol;
  calcTrade = t;
  if ($('rr-calc')) { if (changed) calcRender(); else calcUpdate(); }
}

/* ---------- Trade setup card ---------- */

function paintTrade(symbol, m) {
  const t = m?.trade ?? null;

  const tag = $('setup-tag');
  if (tag) {
    const action = t?.action;
    const cls = action === 'LONG' ? 'tag--up' : action === 'SHORT' ? 'tag--down' : 'tag--neutral';
    tag.className = `tag ${cls} tag--sm`;
    tag.textContent = action === 'LONG' ? '▲ LONG' : action === 'SHORT' ? '▼ SHORT' : action || 'NO SETUP';
    if (t?.holding && (action === 'LONG' || action === 'SHORT')) {
      tag.textContent += ' · HOLDING';
      tag.title = t.holdNote || 'Holding the earlier position';
    } else tag.removeAttribute('title');
  }

  setText('setup-entry', level(symbol, t?.entry ?? null));
  setText('setup-stop', level(symbol, t?.stopLoss ?? null));
  setText('setup-target', level(symbol, t?.takeProfit ?? null));

  const rr =
    t?.riskReward ??
    (t && t.risk && t.reward !== null ? t.reward / t.risk : null);
  setText('setup-rr', rr === null ? '—' : `1 : ${Number.isInteger(rr) ? rr : rr.toFixed(2)}`);

  const riskBar = $('setup-rr-risk');
  const rewardBar = $('setup-rr-reward');
  if (riskBar) riskBar.style.flex = '1';
  if (rewardBar) rewardBar.style.flex = rr === null ? '1' : String(rr);

  setText('setup-risk', `Risk ${distance(symbol, t?.risk ?? null)}`);
  setText('setup-reward', `Reward ${distance(symbol, t?.reward ?? null)}`);

  const notes = $('setup-notes');
  if (notes) {
    const rows = [
      ['note-entry', t?.entryType],
      ['note-stop', t?.stopSource],
      ['note-target', t?.targetSource],
    ];
    rows.forEach(([id, text]) => setText(id, text || '—'));
    if (t?.holding && t.holdNote) setText('note-entry', `${t.holdNote}${t.entryType ? ` · ${t.entryType}` : ''}`);
    notes.hidden = !t || rows.every(([, text]) => !text);
  }

  paintCalc(symbol, t);
}

/* ==========================================================
   Chart (with timeframe switching)

   How it stays accurate:
   - bad candles (zero / negative / wildly off-scale prices) are
     dropped before the axis is worked out, so one bad row can't
     squash every other candle against the bottom;
   - the SVG viewBox always equals its real pixel size, so nothing
     is stretched (labels were squashed on phones before);
   - the price axis uses "nice" round tick values;
   - entry / stop / target are placed with the same y() function as
     the candles, and nearby levels widen the axis so they sit next
     to the candles instead of being pushed off-screen.
   ========================================================== */

const CHART_FONT = "'Space Mono', monospace";
const CHART_FONT_SIZE = 11;
const CHAR_W = CHART_FONT_SIZE * 0.62; // approx. width of one Space Mono glyph

let currentTimeframe = '1D';
let currentMarket = null;
let currentSymbol = null;
let chartObserver = null;
let lastChartSize = { W: 0, H: 0 };

/** Drop candles that can't be real, then sort and de-duplicate. */
function cleanCandles(raw, timeframe) {
  const keyOf = (c) => (timeframe === '1D' ? c.date : c.time);

  const parsed = (Array.isArray(raw) ? raw : []).map((c) => ({
    ...c,
    open: Number(c.open),
    high: Number(c.high),
    low: Number(c.low),
    close: Number(c.close),
  }));

  // 0. keep only the latest continuous run, so stale history mixed into the
  //    array can't skew the axis or the median check below
  const t = (c) => Date.parse(keyOf(c));
  const sorted = parsed.filter((c) => Number.isFinite(t(c))).sort((a, b) => t(a) - t(b));
  const maxGap = (timeframe === '1D' ? 14 : 5) * 86400000;
  let s = sorted.length - 1;
  while (s > 0 && t(sorted[s]) - t(sorted[s - 1]) <= maxGap) s--;
  const recent = sorted.slice(s);

  // 1. numbers must be finite, positive and high >= low
  let rows = recent.filter(
    (c) =>
      [c.open, c.high, c.low, c.close].every((n) => Number.isFinite(n) && n > 0) &&
      c.high >= c.low
  );

  // 2. every price must sit within +/-50% of the median close
  if (rows.length) {
    const closes = rows.map((c) => c.close).sort((a, b) => a - b);
    const median = closes[Math.floor(closes.length / 2)];
    const ok = (n) => n >= median * 0.5 && n <= median * 1.5;
    rows = rows.filter((c) => ok(c.open) && ok(c.high) && ok(c.low) && ok(c.close));
  }

  // 3. wicks must contain the candle body
  rows = rows.map((c) => ({
    ...c,
    high: Math.max(c.high, c.open, c.close),
    low: Math.min(c.low, c.open, c.close),
  }));

  // 4. one candle per date/time, oldest first
  const byKey = new Map();
  rows.forEach((c, i) => byKey.set(keyOf(c) ?? `#${i}`, c));
  rows = [...byKey.values()];
  rows.sort((a, b) => {
    const ta = Date.parse(keyOf(a));
    const tb = Date.parse(keyOf(b));
    return Number.isFinite(ta) && Number.isFinite(tb) ? ta - tb : 0;
  });

  return { rows, dropped: parsed.length - rows.length };
}

/** Round, evenly spaced axis values (1, 2, 5 x 10^n). */
function niceTicks(lo, hi, target) {
  const raw = (hi - lo) / Math.max(target, 1);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag;

  const first = Math.ceil(lo / step - 1e-9);
  const last = Math.floor(hi / step + 1e-9);
  const ticks = [];
  for (let k = first; k <= last; k++) ticks.push(k * step);

  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return { ticks: ticks.length ? ticks : [lo, hi], decimals };
}


/* ==========================================================
   Live hourly feed

   live_hourly/latest is refreshed every hour by the "Hourly Live
   Candles" workflow (fetch only, the model is not re-run). Those
   candles are merged over the stored 1H candles, and the day's
   entry / stop / target are checked against them to show whether
   the limit order has filled, hit its stop or reached its target.
   ========================================================== */

let liveData = null;          // hourly feed { candles, source, updatedAt } for the open market, or null
let liveFifteen = null;       // 15-minute feed, same shape, or null
let unsubLive = null;
let unsubFifteen = null;
let forecastDayIso = null;

/** Stored 1H candles + live candles, one entry per hour (live wins), times as ISO strings. */
function mergeLive(raw, live) {
  const byMs = new Map();
  const put = (c, isLive) => {
    const ms = toMs(c?.time);
    if (Number.isFinite(ms)) byMs.set(ms, { ...c, time: new Date(ms).toISOString(), live: isLive });
  };
  (Array.isArray(raw) ? raw : []).forEach((c) => put(c, false));
  (live?.candles || []).forEach((c) => put(c, true));
  return [...byMs.values()];
}

/**
 * Hourly candles rebuilt from 15-minute candles (open of the first, highest high, lowest low, close of
 * the last). The 15-minute feed refreshes every 15 minutes, the hourly feed only once an hour, so this is
 * what keeps the 1H and 1D candles on the same prices as the 15m chart. An hour is only rebuilt when its
 * first 15-minute bar is present (otherwise the open would be wrong); the hour still forming is flagged partial.
 */
export function hourlyFromFifteen(feed) {
  const HOUR = 3600000;
  const buckets = new Map();
  [...(feed?.candles ?? [])]
    .map((c) => ({ ...c, ms: toMs(c.time) }))
    .filter((c) => Number.isFinite(c.ms))
    .sort((a, b) => a.ms - b.ms)
    .forEach((c) => {
      const h = Math.floor(c.ms / HOUR) * HOUR;
      const b = buckets.get(h);
      if (!b) buckets.set(h, { first: c.ms, n: 1, time: new Date(h).toISOString(), open: c.open, high: c.high, low: c.low, close: c.close, partial: Boolean(c.partial) });
      else {
        b.n += 1;
        b.high = Math.max(b.high, c.high);
        b.low = Math.min(b.low, c.low);
        b.close = c.close;
        b.partial = Boolean(c.partial);
      }
    });
  return [...buckets.entries()]
    .filter(([h, b]) => b.first === h)                       // starts on the hour
    .map(([, b]) => ({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close, partial: b.partial || b.n < 4 }));
}

/** Hourly feed with the hours the 15-minute feed covers replaced by the 15-minute-built candles. */
export function combineHourly(hourly, fifteen) {
  const derived = hourlyFromFifteen(fifteen);
  if (!derived.length) return hourly;
  const byMs = new Map();
  (hourly?.candles ?? []).forEach((c) => byMs.set(toMs(c.time), c));
  derived.forEach((c) => byMs.set(toMs(c.time), c));
  return { ...(hourly ?? { source: 'tv-15m', updatedAt: fifteen?.updatedAt ?? null }), candles: [...byMs.values()] };
}

const liveHourly = () => combineHourly(liveData, liveFifteen);

/** The live feed whose newest candle is the most recent (15-minute normally beats hourly). */
function freshestLive() {
  const newest = (f) => (f?.candles?.length ? Math.max(...f.candles.map((c) => toMs(c.time)).filter(Number.isFinite)) : -Infinity);
  return newest(liveFifteen) >= newest(liveData) ? (liveFifteen || liveData) : liveData;
}

/** Trading day of an hour (futures reopen ~22:00-23:00 UTC, so +2h puts that open on the next day). */
const tradingDay = (ms, weekends = false) => new Date(ms + (weekends ? 0 : 2) * 3600000).toISOString().slice(0, 10);

/**
 * Daily candles + the days the live hourly candles add or extend.
 * - a day after the last stored daily candle is built from its hourly candles;
 * - the newest live day that already has a stored candle gets its high / low stretched and its close moved;
 * - older stored days are left exactly as the daily pipeline saved them.
 * The candle for a day that is still trading is flagged `partial` (drawn dotted).
 */
export function mergeDaily(raw, live, weekends = false) {
  const daily = (Array.isArray(raw) ? raw : []).map((c) => ({ ...c }));
  if (!live?.candles?.length) return daily;

  const days = new Map();
  [...live.candles]
    .map((c) => ({ ...c, ms: toMs(c.time) }))
    .filter((c) => Number.isFinite(c.ms))
    .sort((a, b) => a.ms - b.ms)
    .forEach((c) => {
      const d = tradingDay(c.ms, weekends);
      const a = days.get(d);
      if (!a) days.set(d, { date: d, open: c.open, high: c.high, low: c.low, close: c.close, partial: Boolean(c.partial), live: true });
      else {
        a.high = Math.max(a.high, c.high);
        a.low = Math.min(a.low, c.low);
        a.close = c.close;
        a.partial = Boolean(c.partial);
      }
    });

  const dates = [...days.keys()].sort();
  const newest = dates[dates.length - 1];

  // While today is still trading, the daily file may hold an unfinished candle for today (or a
  // Sunday one). It is dropped so the chart has ONE current-day candle, built from the hourly bars.
  if (days.get(newest).partial) {
    const cut = Date.parse(`${newest}T00:00:00Z`);
    for (let i = daily.length - 1; i >= 0; i--) {
      const t = Date.parse(daily[i].date);
      if (!Number.isFinite(t)) continue;
      const dow = new Date(t).getUTCDay();
      if (t >= cut || (!weekends && (dow === 0 || dow === 6) && t >= cut - 3 * 86400000)) daily.splice(i, 1);
    }
  }
  const lastStored = daily.map((c) => c.date).filter(Boolean).sort().pop() || '';

  dates.forEach((d) => {
    const a = days.get(d);
    if (d > lastStored) {
      const dow = new Date(`${d}T00:00:00Z`).getUTCDay();
      if (weekends || (dow !== 0 && dow !== 6)) daily.push(a);       // never a weekend candle (except Bitcoin)
    } else if (d === lastStored && d === newest) {
      const c = daily.find((x) => x.date === d);
      if (c) {
        c.high = Math.max(Number(c.high), a.high);
        c.low = Math.min(Number(c.low), a.low);
        c.close = a.close;
        c.partial = a.partial;
        c.live = true;
      }
    }
  });
  return daily;
}

/** Index / gold futures have no Saturday or Sunday session. A weekend-dated daily candle is only the
 *  first hour or two of Sunday evening's open, so it is dropped (that hour belongs to Monday's candle). */
export const dropWeekendDays = (arr, keepWeekends = false) =>
  (Array.isArray(arr) ? arr : []).filter((c) => {
    if (keepWeekends) return true;
    const t = Date.parse(c?.date);
    if (!Number.isFinite(t)) return true;
    const dow = new Date(t).getUTCDay();
    return dow !== 0 && dow !== 6;
  });

/** Cleaned candles for a timeframe ('1D' | '1H' | '15m'), with the live feeds merged in. */
function chartRows(m, tf) {
  if (tf === '1D') {
    const wk = Boolean(m?.weekends);
    const lh = liveHourly();
    const daily = lh ? mergeDaily(m?.candles, lh, wk) : m?.candles;
    return cleanCandles(dropWeekendDays(daily, wk), '1D');
  }
  if (tf === '15m') {
    // there are no stored 15-minute candles: the chart is the live_fifteen feed
    return cleanCandles(mergeLive([], liveFifteen), '15m');
  }
  const lh = liveHourly();
  return cleanCandles(lh ? mergeLive(m?.candlesH1, lh) : m?.candlesH1, '1H');
}

/**
 * Walks the candles from the moment the order existed and reports what it did.
 *
 * The rules that keep a stop from firing without the entry having been triggered first:
 *  - the entry is triggered only when price actually TRADES AT the entry: a candle whose range contains it,
 *    or a gap that jumped over it. A candle that sits entirely on one side of the entry never fills the
 *    order, however far it went (so a short whose entry is below the market is not "filled" by the market
 *    simply being above it).
 *  - the stop and the target are only looked at AFTER the order has filled.
 *  - on the candle that fills the order, the stop only counts when price got to the entry BEFORE the stop.
 *    The candle's open says which way price was travelling: opened on the stop's side of the entry means the
 *    stop level traded first, so that candle cannot stop the trade out (unless it closes beyond the stop).
 *  - the fill candle cannot reach the target, and the stop wins a tie on later candles (as in the model's
 *    training simulation).
 * `fromMs` is the start of the forecast day: candles before it are ignored, and the last candle before it is
 * the price the day opened from.
 */
export function evaluateTrade(t, rows, fromMs) {
  if (!t || (t.action !== 'LONG' && t.action !== 'SHORT')) return null;
  if (![t.entry, t.stopLoss, t.takeProfit].every(Number.isFinite)) return null;
  const long = t.action === 'LONG';
  const risk = Math.abs(t.entry - t.stopLoss);
  if (!(risk > 0)) return null;
  const first = rows.findIndex((c) => toMs(c.time) >= fromMs);
  if (first < 0) return { state: 'pending' };
  const bars = rows.slice(first);
  let prevClose = first > 0 && Number.isFinite(rows[first - 1].close) ? rows[first - 1].close : null;

  const hitStop = (c) => (long ? c.low <= t.stopLoss : c.high >= t.stopLoss);
  const hitTarget = (c) => (long ? c.high >= t.takeProfit : c.low <= t.takeProfit);
  const rOf = (p) => (long ? p - t.entry : t.entry - p) / risk;
  const beyondStop = (p) => (long ? p <= t.stopLoss : p >= t.stopLoss);

  let fill = null;
  let missed = null;      // the target traded before the entry did; the order stays live, so a later return to the entry still fills it
  for (const c of bars) {
    const prev = prevClose;
    prevClose = Number.isFinite(c.close) ? c.close : prevClose;
    if (!fill) {
      const inRange = c.low <= t.entry && t.entry <= c.high;
      const gapped = prev !== null && Number.isFinite(c.open) &&
        ((prev < t.entry && c.open > t.entry) || (prev > t.entry && c.open < t.entry));
      if (inRange || gapped) {
        fill = { time: c.time };
        // did price reach the entry before the stop on this candle?
        const openedOnStopSide = !gapped && Number.isFinite(c.open) && (long ? c.open < t.entry : c.open > t.entry);
        const stoppedHere = hitStop(c) && (!openedOnStopSide || beyondStop(c.close));
        if (stoppedHere) return { state: 'stopped', fill, exit: { time: c.time, price: t.stopLoss }, r: -1 };
      } else if (!missed && hitTarget(c)) {
        missed = { time: c.time, price: t.takeProfit };
      }
      continue;
    }
    if (hitStop(c)) return { state: 'stopped', fill, exit: { time: c.time, price: t.stopLoss }, r: -1 };
    if (hitTarget(c)) return { state: 'target', fill, exit: { time: c.time, price: t.takeProfit }, r: rOf(t.takeProfit) };
  }
  const last = bars[bars.length - 1];
  if (fill) return { state: 'open', fill, r: rOf(last.close), price: last.close };
  if (missed) return { state: 'missed', exit: missed };
  return { state: 'waiting', price: last.close, away: Math.abs(last.close - t.entry) };
}

/** When the forecast on screen was made (ms). Only price action AFTER this can trigger or stop its trade. */
function predictionIssuedMs(m) {
  for (const v of [m?.slot?.at, m?.issuedAt, m?.generatedAt]) {
    const ms = v instanceof Date ? v.getTime()
      : typeof v === 'number' ? v
      : typeof v === 'string' && /T\d{2}:\d{2}|\d{2}:\d{2}/.test(v) ? toMs(v)   // a date with no time can't be used
      : NaN;
    if (Number.isFinite(ms)) return ms;
  }
  return NaN;
}

/**
 * Status of one market's trade, judged on 15-minute candles only (see below). Shared by the Markets page and the
 * dashboard / watchlist cards, so every place shows the same answer. `feed` is that market's live_fifteen snapshot.
 */
export function tradeStatusFor(m, feed, fallbackDayIso = null) {
  const t = m?.trade;
  const dayIso = m?.forecastDay ?? fallbackDayIso;
  if (!t || !dayIso) return null;
  const dayMs = Date.parse(`${dayIso}T00:00:00Z`);
  // a London / New York / evening forecast must not be "triggered" by price that moved before it existed
  // a trade the evening update is only HOLDING keeps counting from when it was first issued (its fill, if any,
  // already happened), not from the evening run
  const heldMs = t.holding && t.issuedAt ? toMs(t.issuedAt) : NaN;
  const issuedMs = Number.isFinite(heldMs) ? heldMs : predictionIssuedMs(m);
  const fromMs = Number.isFinite(issuedMs) ? Math.max(dayMs, issuedMs) : dayMs;

  // Entry / stop / target are judged on the 15-minute candles ONLY, whatever chart is open. A 1H or 1D candle
  // spans a long time, so its high / low "touching" a level says nothing about WHEN (before or after the
  // forecast). Until the 15m feed is loaded and reaches back to the forecast, the trade stays pending and
  // nothing is drawn on the 15m / 1H / 1D charts.
  if (!feed?.candles?.length) return { state: 'pending' };
  const { rows } = cleanCandles(mergeLive([], feed), '15m');
  const firstMs = rows.length ? toMs(rows[0].time) : NaN;
  if (!rows.length || !(firstMs <= fromMs + 900000)) return { state: 'pending' };
  return evaluateTrade(t, rows, fromMs);
}

function tradeStatus() {
  if (!currentMarket?.trade || !forecastDayIso) return null;
  return tradeStatusFor(currentMarket, liveFifteen, forecastDayIso);
}

const signedR = (r) => `${r >= 0 ? '+' : '-'}${Math.abs(r).toFixed(1)}R`;

/** One source of truth for the trade's status: the Trade setup card and the session line both use it. */
function tradeStatusText(st) {
  if (!st) return null;
  // each state builds its own text only when it is the current one (they read fields other states do not have)
  const by = {
    pending: () => ({ long: 'Waiting for 15m candles after this forecast', short: 'waiting for 15m candles' }),
    waiting: () => ({ long: `Limit order waiting · price ${fmt(st.price)}, ${distance(currentSymbol, st.away)} from entry`, short: 'limit order waiting' }),
    open:    () => ({ long: `Filled · open ${signedR(st.r)} · price ${fmt(st.price)}`, short: `filled, open ${signedR(st.r)}` }),
    target:  () => ({ long: `Target reached · ${signedR(st.r)}`, short: `target reached ${signedR(st.r)}` }),
    stopped: () => ({ long: 'Stopped out · -1.0R', short: 'stopped out -1.0R' }),
    missed:  () => ({ long: 'Missed so far · target traded before the entry filled (order still live)', short: 'missed so far (order still live)' }),
  };
  return by[st.state]?.() ?? null;
}

function paintTradeStatus() {
  const el = $('setup-status');
  if (el) {
    const st = tradeStatus();
    const txt = tradeStatusText(st);
    if (!st || !txt) el.hidden = true;
    else {
      el.dataset.tone = { target: 'up', stopped: 'down', open: st.r >= 0 ? 'up' : 'down' }[st.state] || 'flat';
      el.textContent = txt.long;
      el.hidden = false;
    }
  }
  syncSessionTrade();
}

/** The trade part of the session line, always the same status the Trade setup card shows. */
function syncSessionTrade() {
  const el = $('session-trade');
  if (!el) return;
  const txt = tradeStatusText(tradeStatus());
  el.textContent = txt ? ` · trade ${txt.short}` : '';
}

/* ==========================================================
   SMC overlay (subtle, optional)

   The model exports a small set of drawings per timeframe
   (m.smc.daily / m.smc.h1): the nearest still-valid zones, the
   nearest unswept liquidity, the last structure break and recent
   sweeps. They are drawn faintly *behind* the candles; hover any
   of them for the details. Everything is toggled from the chart
   header and remembered in localStorage.

   Colours: every zone type has its own colour (see zones.js):
   FVG orange, OB blue, IFVG purple, breaker red, sweep pink,
   BOS teal, CHoCH lime, liquidity slate. Direction is shown by
   the ▲/▼ in the label and the border: solid = bullish,
   dashed = bearish.
   ========================================================== */

const SMC_STORE = 'molina:smc';
const smcState = { on: false, layers: { zones: true, levels: true, structure: true } };

const RGB = { mute: zoneRgb('liq') };
const ZONE_LABEL = { fvg: 'FVG', ob: 'OB', ifvg: 'IFVG', breaker: 'BRK' };
const ZONE_NAME = { fvg: 'fair value gap', ob: 'order block', ifvg: 'inverse FVG', breaker: 'breaker block' };

function loadSmcState() {
  try {
    const s = JSON.parse(localStorage.getItem(SMC_STORE) || 'null');
    if (!s) return;
    if (typeof s.on === 'boolean') smcState.on = s.on;
    Object.keys(smcState.layers).forEach((k) => {
      if (typeof s.layers?.[k] === 'boolean') smcState.layers[k] = s.layers[k];
    });
  } catch { /* storage unavailable - keep defaults */ }
}

function saveSmcState() {
  try { localStorage.setItem(SMC_STORE, JSON.stringify(smcState)); } catch { /* ignore */ }
}

const toMs = (v) => {
  if (typeof v !== 'string') return NaN;
  let s = /^\d{4}-\d{2}-\d{2} /.test(v) ? v.replace(' ', 'T') : v;
  if (/T\d{2}:\d{2}(:\d{2}(\.\d+)?)?$/.test(s)) s += 'Z'; // no zone given = UTC
  return Date.parse(s);
};

/** Build the SVG for the overlay. `back` goes under the candles, `front` over them. */
function buildSmcOverlay({ set, candles, isH1, ageUnit, PAD, plotW, plotH, plotRight, barW, y, lo, hi, layers }) {
  const out = { back: '', front: '', zones: 0, levels: 0 };
  if (!set || !candles.length) return out;

  const keyOf = (c) => (isH1 ? c.time : c.date);
  const tms = candles.map((c) => toMs(keyOf(c)));
  const first = tms[0];
  const last = tms[tms.length - 1];
  const idxAt = (v) => {
    const t = toMs(v);
    if (!Number.isFinite(t) || t > last) return null;
    if (t <= first) return 0;
    const i = tms.findIndex((x) => x >= t);
    return i < 0 ? null : i;
  };
  const xl = (i) => PAD.left + i * barW;
  const xc = (i) => PAD.left + i * barW + barW / 2;
  const inView = (a, b) => b >= lo && a <= hi;
  const unit = ageUnit ?? (isH1 ? 'h' : 'd');

  out.back += `<defs><clipPath id="smc-clip"><rect x="${PAD.left}" y="${PAD.top}" width="${plotW}" height="${plotH}"/></clipPath></defs><g clip-path="url(#smc-clip)">`;

  if (layers.zones) {
    // keep the zones that are really on this chart (price in view, not closed through yet), THEN cap the
    // count: capping first let far-away zones use up the slots and hid the ones next to the candles
    const drawable = (set.zones || []).filter((z) => {
      if (!inView(z.bottom, z.top)) return false;
      const i0 = idxAt(z.start);
      if (i0 === null) return false;
      const up = z.dir === 'bull';
      return !candles.slice(i0 + 1).some((c) => (up ? c.close < z.bottom : c.close > z.top));
    });
    drawable.slice(0, 8).forEach((z) => {
      if (!inView(z.bottom, z.top)) return;
      const i = idxAt(z.start);
      if (i === null) return;
      const bull = z.dir === 'bull';
      // a zone that a later candle has closed through is used up: it is not drawn
      if (candles.slice(i + 1).some((c) => (bull ? c.close < z.bottom : c.close > z.top))) return;
      const rgb = zoneRgb(zoneKey(z.kind));
      const yT = y(Math.min(z.top, hi));
      const yB = y(Math.max(z.bottom, lo));
      const x0 = xl(i);
      const h = Math.max(yB - yT, 1.5);
      const tip = `${bull ? 'Bullish' : 'Bearish'} ${ZONE_NAME[z.kind] || z.kind} · ` +
        `${fmt(z.bottom)} – ${fmt(z.top)} · touched ${z.touches}× · ${z.age}${unit} old` +
        (Number.isFinite(z.strength) ? ` · strength ${Math.round(z.strength * 100)}` : '');
     // after — label right-aligned inside the plot, just left of the gutter
          const labelY = h >= 12 ? yT + 10 : yT - 2;
          out.back +=
            `<g><title>${tip}</title>` +
            `<rect x="${x0}" y="${yT}" width="${Math.max(plotRight - x0, 1)}" height="${h}" fill="rgba(${rgb},0.10)" ` +
            `stroke="rgba(${rgb},0.45)" stroke-width="1"${bull ? '' : ' stroke-dasharray="3 3"'}/>` +
            (z.kind === 'ob' ? `<line x1="${x0}" y1="${yT}" x2="${x0}" y2="${yT + h}" stroke="rgba(${rgb},0.75)" stroke-width="2"/>` : '') +
            `<text x="${plotRight - 4}" y="${labelY}" text-anchor="end" font-size="9" font-family="${CHART_FONT}" fill="rgba(${rgb},0.9)">${bull ? '▲' : '▼'} ${ZONE_LABEL[z.kind] || z.kind}</text>` +
            '</g>';
      out.zones += 1;
    });
  }

  if (layers.levels) {
    (set.levels || []).forEach((l) => {
      if (l.price < lo || l.price > hi) return;
      const i = idxAt(l.start);
      if (i === null) return;
      const yy = y(l.price);
      const bsl = l.type === 'bsl';
      out.back +=
        `<g><title>${bsl ? 'Buy-side liquidity (unswept high)' : 'Sell-side liquidity (unswept low)'} · ${fmt(l.price)}</title>` +
        `<line x1="${xc(i)}" y1="${yy}" x2="${plotRight}" y2="${yy}" stroke="rgba(${RGB.mute},0.5)" stroke-dasharray="1 4" stroke-linecap="round"/>` +
        `<text x="${plotRight - 4}" y="${yy - 3}" text-anchor="end" font-size="9" font-family="${CHART_FONT}" fill="rgba(${RGB.mute},0.8)">${bsl ? 'BSL' : 'SSL'}</text></g>`;
      out.levels += 1;
    });

    const sweepRgb = zoneRgb('sweep');
    (set.sweeps || []).forEach((sw) => {
      if (sw.price < lo || sw.price > hi) return;
      const i = idxAt(sw.time);
      if (i === null) return;
      const cx = xc(i);
      const cy = y(sw.price) + (sw.dir === 'bear' ? -6 : 6);
      out.front +=
        `<g><title>Liquidity sweep (${sw.dir === 'bear' ? 'highs' : 'lows'} taken) · ${fmt(sw.price)}</title>` +
        `<path d="M${cx} ${cy - 3.5} L${cx + 3.5} ${cy} L${cx} ${cy + 3.5} L${cx - 3.5} ${cy} Z" fill="rgba(${sweepRgb},0.85)"/></g>`;
      out.levels += 1;
    });
  }

  if (layers.structure) {
    (set.structure || []).forEach((st) => {
      if (st.price < lo || st.price > hi) return;
      const i0 = idxAt(st.from);
      const i1 = idxAt(st.to);
      if (i0 === null || i1 === null || i1 <= i0) return;
      const bull = st.dir === 'bull';
      const rgb = zoneRgb(zoneKey(st.type));
      const yy = y(st.price);
      out.back +=
        `<g><title>${bull ? 'Bullish' : 'Bearish'} ${st.type} · broke ${fmt(st.price)}</title>` +
        `<line x1="${xc(i0)}" y1="${yy}" x2="${xc(i1)}" y2="${yy}" stroke="rgba(${rgb},0.7)" stroke-dasharray="4 3"/>` +
        `<text x="${(xc(i0) + xc(i1)) / 2}" y="${yy - 3}" text-anchor="middle" font-size="9" font-family="${CHART_FONT}" fill="rgba(${rgb},0.9)">${bull ? '▲' : '▼'} ${st.type}</text></g>`;
      out.levels += 1;
    });
  }

  out.back += '</g>';
  return out;
}

function syncSmcControls() {
  const btn = $('smc-toggle');
  const layersEl = $('smc-layers');
  const has = Boolean(currentMarket?.smc);
  const active = has && smcState.on;

  if (btn) {
    btn.disabled = !has;
    btn.setAttribute('aria-pressed', String(active));
    btn.title = has ? 'Show model-detected SMC zones on the chart' : 'SMC drawings appear after the next model run';
  }
  if (layersEl) {
    layersEl.hidden = !active;
    layersEl.querySelectorAll('[data-smc-layer]').forEach((b) => {
      const on = smcState.layers[b.dataset.smcLayer] !== false;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-pressed', String(on));
    });
  }
  if (!active) setText('smc-note', '');
}

function bindSmcControls() {
  const btn = $('smc-toggle');
  if (btn && !btn.dataset.bound) {
    btn.dataset.bound = '1';
    btn.addEventListener('click', () => {
      smcState.on = !smcState.on;
      saveSmcState();
      syncSmcControls();
      paintChart();
    });
  }
  document.querySelectorAll('[data-smc-layer]').forEach((b) => {
    if (b.dataset.bound) return;
    b.dataset.bound = '1';
    b.addEventListener('click', () => {
      const k = b.dataset.smcLayer;
      smcState.layers[k] = !(smcState.layers[k] !== false);
      saveSmcState();
      syncSmcControls();
      paintChart();
    });
  });
}

function paintChart() {
  const svg = $('price-chart');
  const lastDateEl = $('chart-last-date');
  const titleEl = $('chart-title');
  if (!svg) return;

  const wrap = svg.parentElement;
  if (wrap) wrap.style.paddingRight = '0';
  svg.style.width = '100%';
  svg.style.height = '100%';

  const rect = svg.getBoundingClientRect();
  const W = Math.round(rect.width);
  const H = Math.round(rect.height);
  if (W < 50 || H < 50) return;
  lastChartSize = { W, H };
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');

  const narrow = W < 520;
  const m = currentMarket;
  const tf = currentTimeframe;
  const isH1 = tf !== '1D';                     // intraday (1H or 15m): candles are keyed by time
  const tfName = tf === '15m' ? '15-minute' : tf === '1H' ? 'hourly' : 'daily';
  const activeLive = tf === '15m' ? liveFifteen : tf === '1H' ? (liveData ?? liveFifteen) : null;

  const { rows, dropped } = chartRows(m, tf);

  if (dropped > 0) {
    console.warn(
      `[chart] ${currentSymbol} ${currentTimeframe}: ignored ${dropped} bad candle(s). ` +
      'Check the source CSV for zero, negative or off-scale prices.'
    );
  }
    //  number of candles to show, depending on the timeframe and whether the chart is narrow or wide
      const COUNTS = {
        '1D':  { narrow: 20, wide: 50 },
        '1H':  { narrow: 20, wide: 100 },
        '15m': { narrow: 24, wide: 96 },
      };
      const n = COUNTS[currentTimeframe][narrow ? 'narrow' : 'wide'];
      const candles = rows.slice(-n);

  if (tf === '1H' && candles.length > 1) {
    // diagnostic: report any missing hour in the visible range (open the browser console to see it)
    const gaps = [];
    for (let i = 1; i < candles.length; i++) {
      const d = (toMs(candles[i].time) - toMs(candles[i - 1].time)) / 3600000;
      if (d > 1) gaps.push(`${candles[i - 1].time} -> ${candles[i].time} (${d - 1}h missing)`);
    }
    console.info(`[chart] ${currentSymbol} 1H last 4:`, candles.slice(-4).map((c) => `${c.time}${c.live ? ' live' : ' stored'}`));
    if (gaps.length) console.info(`[chart] ${currentSymbol} 1H gaps:`, gaps);
  }

  if (titleEl) {
    titleEl.textContent = `Price, ${candles.length} ${tfName} candles`;
  }

  if (!candles.length) {
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#8a8d91" font-size="14" font-family="${CHART_FONT}">${tf === '15m' ? 'Waiting for live 15-minute data' : `No ${tfName} data`}</text>`;
    if (lastDateEl) lastDateEl.textContent = '';
    if ($('live-note')) $('live-note').hidden = true;
    return;
  }

  if (lastDateEl) {
    const last = candles[candles.length - 1];
    lastDateEl.textContent =
      `Last: ${formatCandleLabel(last, currentTimeframe)}` +
      (dropped ? ` · ${dropped} bad candle${dropped === 1 ? '' : 's'} hidden` : '');
  }

  // live feed time: own element in the SMC row (the header line is hidden on some phones)
  const liveEl = $('live-note');
  if (liveEl) {
    liveEl.hidden = !(isH1 && activeLive);

    let shown = null;
    if (tf === '15m') {
      // newest 15-minute candle in the feed (21:15 in the feed) shown as 23:15 UTC
      const newest = Math.max(
        ...(activeLive?.candles ?? []).map((c) => toMs(c.time)).filter(Number.isFinite)
      );
      if (Number.isFinite(newest)) shown = new Date(newest + 2 * 3600000);
    } else if (activeLive?.updatedAt) {
      // hourly feed: update time + 1 hour
      shown = new Date(activeLive.updatedAt.getTime() + 3600000);
    }

    liveEl.textContent = shown
      ? `● live ${String(shown.getUTCHours()).padStart(2, '0')}:${String(shown.getUTCMinutes()).padStart(2, '0')} SAST`
      : '● live';
  }

  /* ----- Price range ----- */
  const lastClose = candles[candles.length - 1].close;
  const minP = Math.min(...candles.map((c) => c.low));
  const maxP = Math.max(...candles.map((c) => c.high));
  const span = maxP - minP || lastClose * 0.01;
  const reach = Math.max(span * 0.75, lastClose * 0.015);

  const t = m?.trade;
  const levels = [
    { key: 'TP',    price: t?.takeProfit, color: '#22c55e' },
    { key: 'Entry', price: t?.entry,      color: '#c8ff00' },
    { key: 'SL',    price: t?.stopLoss,   color: '#ef4444' },
  ].filter((l) => Number.isFinite(l.price) && l.price > 0);

  levels.forEach((l) => {
    l.near = l.price >= minP - reach && l.price <= maxP + reach;
  });

  let lo = minP;
  let hi = maxP;
  levels.filter((l) => l.near).forEach((l) => {
    lo = Math.min(lo, l.price);
    hi = Math.max(hi, l.price);
  });

  if (hi - lo < lastClose * 1e-6) {
    lo -= lastClose * 0.005;
    hi += lastClose * 0.005;
  } else {
    const pad = (hi - lo) * 0.06;
    lo -= pad;
    hi += pad;
  }

  /* ----- Layout in real pixels ----- */
  const { ticks, decimals } = niceTicks(lo, hi, H < 260 ? 4 : 6);
  const fmtTick = (v) =>
    v.toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals });

  const widest = Math.max(...ticks.map((v) => fmtTick(v).length));

  // ----- Reserve a right-side gutter for the level tags -----
  // Compute the widest tag ("Entry 25,291.00") so the gutter fits it comfortably.
  const levelTexts = levels.map((l) => `${l.key} ${fmt(l.price)}`);
  const widestLevel = levelTexts.reduce((max, s) => Math.max(max, s.length), 0);
  const levelTagW = widestLevel ? Math.ceil(widestLevel * CHAR_W) + 12 : 0;
  // Extra breathing room after the tag so it doesn't kiss the SVG edge.
  const rightGutter = widestLevel ? levelTagW + 14 : (narrow ? 8 : 16);

  const PAD = {
    left: Math.ceil(widest * CHAR_W) + 14,
    right: rightGutter,
    top: 14,
    bottom: 28,
  };
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;
  const plotRight = PAD.left + plotW;
  const plotBottom = PAD.top + plotH;

  const y = (p) => PAD.top + plotH - ((p - lo) / (hi - lo)) * plotH;
  const barW = plotW / candles.length;
  const bodyW = Math.min(Math.max(barW * 0.62, 1.5), 14);

  let html = '';
  let smcFront = '';

  /* ----- Gridlines + price axis ----- */
  ticks.forEach((price) => {
    const yPix = y(price);
    if (yPix < PAD.top - 1 || yPix > plotBottom + 1) return;
    html += `<line x1="${PAD.left}" y1="${yPix}" x2="${plotRight}" y2="${yPix}" stroke="#1a2124" stroke-width="1"/>`;
    html += `<text x="${PAD.left - 8}" y="${yPix + 4}" text-anchor="end" fill="#8a8d91" font-size="${CHART_FONT_SIZE}" font-family="${CHART_FONT}">${fmtTick(price)}</text>`;
  });

  /* ----- SMC overlay: zones / lines sit behind the candles ----- */
  if (smcState.on && m?.smc) {
    const ov = buildSmcOverlay({
      set: m.smc[tf === '15m' ? 'm15' : isH1 ? 'h1' : 'daily'], candles, isH1, ageUnit: tf === '15m' ? '×15m' : undefined,
      PAD, plotW, plotH, plotRight, barW, y, lo, hi, layers: smcState.layers,
    });
    html += ov.back;
    smcFront = ov.front;
    const parts = [];
    if (ov.zones) parts.push(`${ov.zones} zone${ov.zones === 1 ? '' : 's'}`);
    if (ov.levels) parts.push(`${ov.levels} level${ov.levels === 1 ? '' : 's'}`);
    setText('smc-note', tf === '15m' && !m.smc.m15
      ? '15m zones appear after the next model run'
      : parts.length ? parts.join(' · ') : 'Nothing to draw in view');
  }

  /* ----- The zone the entry sits on (shown with the SMC toggle + Zones layer) ----- */
  const ez = t?.entryZone;
  if (ez && smcState.on && smcState.layers.zones && ez.top >= lo && ez.bottom <= hi) {   // only with SMC + Zones on
    const yT = y(Math.min(ez.top, hi));
    const yB = y(Math.max(ez.bottom, lo));
    const h = Math.max(yB - yT, 2);
    const str = Number.isFinite(ez.strength) ? ` · strength ${Math.round(ez.strength * 100)}` : '';
    const name = `${ez.dir === 'bull' ? 'Demand' : 'Supply'} ${ZONE_NAME[ez.kind] || ez.kind}`;
    html +=
      `<g><title>Entry zone · ${name} (${ez.timeframe}) · ${fmt(ez.bottom)} – ${fmt(ez.top)}${str}</title>` +
      `<rect x="${PAD.left}" y="${yT}" width="${plotW}" height="${h}" fill="rgba(129,140,248,0.12)" ` +
      `stroke="rgba(129,140,248,0.6)" stroke-width="1"/>` +
      `<text x="${PAD.left + 6}" y="${h >= 12 ? yT + 10 : yT - 2}" font-size="9" font-family="${CHART_FONT}" ` +
      `fill="rgba(165,172,255,0.95)">ENTRY ZONE · ${ZONE_LABEL[ez.kind] || ez.kind}${str}</text></g>`;
  }

  /* ----- Candles (now end before the right gutter) ----- */
  candles.forEach((c, i) => {
    const x = PAD.left + i * barW + barW / 2;
    const up = c.close >= c.open;
    const color = up ? '#22c55e' : '#ef4444';

    html += `<line x1="${x}" y1="${y(c.high)}" x2="${x}" y2="${y(c.low)}" stroke="${color}" stroke-width="1"/>`;

    const bodyTop = y(Math.max(c.open, c.close));
    const bodyBot = y(Math.min(c.open, c.close));
    const bodyH = Math.max(bodyBot - bodyTop, 1);
    html += `<rect x="${x - bodyW / 2}" y="${bodyTop}" width="${bodyW}" height="${bodyH}" fill="${color}"/>`;
  });

  html += smcFront;

  /* ----- Entry / stop / target ----- */
  const LABEL_H = 16;
  const plotted = levels.map((l) => ({ ...l, y: y(l.price) }));
  const inside = plotted.filter((l) => l.y >= PAD.top - 1 && l.y <= plotBottom + 1);
  const outside = plotted.filter((l) => !inside.includes(l));

  // Dashed lines stop at the right edge of the plot area (NOT over the gutter).
  inside.forEach((l) => {
    html += `<line x1="${PAD.left}" y1="${l.y}" x2="${plotRight}" y2="${l.y}" stroke="${l.color}" stroke-width="1" stroke-dasharray="6 4"/>`;
  });

  // live markers: where the order filled and where it exited
  const st = tradeStatus();
  if (st && t) {
    // fill / exit times come from the 15m (or hourly) bars, so on the 1H and 1D charts the marker goes on
    // the candle that CONTAINS that time, not one with exactly the same timestamp
    const at = (time) => {
      const ms = toMs(time);
      if (!Number.isFinite(ms)) return -1;
      if (tf === '1D') {
        const day = tradingDay(ms, Boolean(m?.weekends));
        return candles.findIndex((c) => c.date === day);
      }
      const span = tf === '1H' ? 3600000 : 900000;
      const start = Math.floor(ms / span) * span;
      return candles.findIndex((c) => toMs(c.time) === start);
    };
    const mark = (time, price, color, label) => {
      const i = at(time);
      if (i < 0 || price < lo || price > hi) return;
      html += `<g><title>${label} · ${fmt(price)}</title><circle cx="${PAD.left + i * barW + barW / 2}" cy="${y(price)}" r="4.5" fill="none" stroke="${color}" stroke-width="1.6"/></g>`;
    };
    if (st.fill) mark(st.fill.time, t.entry, '#c8ff00', 'Order filled');
    if (st.exit) mark(st.exit.time, st.exit.price, st.state === 'stopped' ? '#ef4444' : '#22c55e', st.state === 'stopped' ? 'Stopped out' : st.state === 'target' ? 'Target reached' : 'Target traded before fill');

        // faint vertical line where this forecast was issued: only touches to its right count
    const issuedMs = predictionIssuedMs(m);
    const ii = isH1 && Number.isFinite(issuedMs) ? at(new Date(issuedMs).toISOString()) : -1;
    if (ii >= 0) {
      const xi = PAD.left + ii * barW + barW / 2;
      html += `<g><title>Forecast issued · only price action after this counts</title>` +
        `<line x1="${xi}" y1="${PAD.top}" x2="${xi}" y2="${plotBottom}" stroke="#8a8d91" stroke-width="1" stroke-dasharray="2 4" opacity="0.6"/>` +
        `<text x="${xi - 4}" y="${PAD.top + 9}" font-size="9" font-family="${CHART_FONT}" fill="#8a8d91" text-anchor="end">forecast</text></g>`;
    }
  }

  // De-overlap the tag y-positions.
  inside.sort((a, b) => a.y - b.y);
  let prev = -Infinity;
  inside.forEach((l) => {
    l.ly = Math.max(l.y, prev + LABEL_H);
    prev = l.ly;
  });
  if (inside.length) {
    inside[inside.length - 1].ly = Math.min(inside[inside.length - 1].ly, plotBottom - LABEL_H / 2);
    for (let i = inside.length - 2; i >= 0; i--) {
      inside[i].ly = Math.min(inside[i].ly, inside[i + 1].ly - LABEL_H);
    }
  }

  // Tags live in the gutter, right-aligned to W - 6 so there is true
  // right-side breathing room and they never cover the last candle.
  const TAG_RIGHT = W - 6;
  inside.forEach((l) => {
    const text = `${l.key} ${fmt(l.price)}`;
    const w = Math.ceil(text.length * CHAR_W) + 10;
    const tx = TAG_RIGHT - w; // left edge of the tag box
    html += `<rect x="${tx}" y="${l.ly - LABEL_H / 2}" width="${w}" height="${LABEL_H}" rx="3" fill="none" stroke="${l.color}" stroke-width="1"/>`;
    html += `<text x="${tx + w / 2}" y="${l.ly + 4}" text-anchor="middle" fill="${l.color}" font-size="${CHART_FONT_SIZE}" font-weight="600" font-family="${CHART_FONT}">${text}</text>`;
  });

  // Far-away levels: compact edge markers, also right-aligned in the gutter.
  let above = 0;
  let below = 0;
  outside.forEach((l) => {
    const isAbove = l.y < PAD.top;
    const edgeY = isAbove ? PAD.top + 10 + above++ * 14 : plotBottom - 6 - below++ * 14;
    html += `<text x="${TAG_RIGHT}" y="${edgeY}" text-anchor="end" fill="${l.color}" font-size="10" font-weight="600" font-family="${CHART_FONT}">${isAbove ? '▲' : '▼'} ${l.key} ${fmt(l.price)}</text>`;
  });

  /* ----- Date axis ----- */
  const labelCount = Math.min(candles.length, W < 380 ? 2 : narrow ? 3 : 5);
  for (let i = 0; i < labelCount; i++) {
    const idx = labelCount === 1 ? 0 : Math.round((candles.length - 1) * (i / (labelCount - 1)));
    const c = candles[idx];
    const x = PAD.left + idx * barW + barW / 2;
    const anchor = i === 0 ? 'start' : i === labelCount - 1 ? 'end' : 'middle';
    const tx = i === 0 ? PAD.left : i === labelCount - 1 ? plotRight : x;
    html += `<text x="${tx}" y="${H - 8}" text-anchor="${anchor}" fill="#8a8d91" font-size="${CHART_FONT_SIZE}" font-family="${CHART_FONT}">${formatCandleLabel(c, currentTimeframe)}</text>`;
  }

  svg.innerHTML = html;
}

/** Redraw when the chart's size changes (rotation, window resize, layout). */
function watchChartSize() {
  const svg = $('price-chart');
  if (!svg || typeof ResizeObserver === 'undefined') return;

  chartObserver?.disconnect();
  chartObserver = new ResizeObserver(() => {
    const el = $('price-chart');
    if (!el || !el.isConnected) {
      chartObserver?.disconnect();
      return;
    }
    const r = el.getBoundingClientRect();
    if (Math.round(r.width) !== lastChartSize.W || Math.round(r.height) !== lastChartSize.H) {
      paintChart();
    }
  });
  chartObserver.observe(svg.parentElement || svg);
}

function bindTimeframeButtons() {
  const buttons = document.querySelectorAll('.tf .chip[data-timeframe]');
  buttons.forEach(btn => {
    if (btn.dataset.bound) return;
    btn.dataset.bound = '1';
    btn.addEventListener('click', () => {
      buttons.forEach(b => {
        b.classList.remove('is-active');
        b.setAttribute('aria-selected', 'false');
      });
      btn.classList.add('is-active');
      btn.setAttribute('aria-selected', 'true');
      currentTimeframe = btn.dataset.timeframe || '1D';
      paintSubtitle();
      paintChart();
    });
  });
}

/* ---------- SMC signals ---------- */

function paintSmc(symbol, m) {
  const grid = $('smc-grid');
  const wide = $('smc-wide');
  if (!grid || !wide) return;

  const signals = Array.isArray(m?.signals) ? m.signals : [];

  if (!signals.length) {
    grid.innerHTML = '<p class="muted-light">No active SMC signals for this market.</p>';
    wide.innerHTML = '';
    return;
  }

  const gridItems = [];
  const wideItems = [];

  signals.forEach(raw => {
    const meta = SIGNAL_META[raw] || { tone: 'neutral', arrow: '◆', description: raw };
    const item = {
      label: raw,
      zone: zoneKey(raw),
      arrow: meta.arrow,
      description: meta.description,
    };
    if (raw.includes('Liquidity') || raw.includes('Sweep')) {
      wideItems.push(item);
    } else {
      gridItems.push(item);
    }
  });

  // each signal tag takes its zone colour (zones.css); ▲/▼ still shows direction
  const signalHtml = (item, extra = '') => `
    <div class="signal${extra}">
      <span class="zone-tag" data-zone="${item.zone}">${item.arrow} ${item.label}</span>
      <p>${item.description}</p>
    </div>
  `;

  grid.innerHTML = gridItems.map((item) => signalHtml(item)).join('');
  wide.innerHTML = wideItems.map((item) => signalHtml(item, 'signal--wide')).join('');
}

/* ---------- Page entry point ---------- */

export async function initMarketPage() {
  const symbol = selectedSymbol();
  loadSmcState();
  unsubLive?.();
  unsubLive = null;
  unsubFifteen?.();
  unsubFifteen = null;
  liveData = null;
  liveFifteen = null;
  // the page is rebuilt with the 1D button active, so the chart must start on 1D too
  // (this variable outlives the page when you switch markets)
  currentTimeframe = '1D';
  currentMarket = null;
  currentSymbol = null;

  setText('mk-symbol', symbol);
  paintSubtitle(symbol);

  try {
    const live = await fetchLatestPredictions();
    if (!$('pred-title') || selectedSymbol() !== symbol) return;

    const m = live?.bySymbol[symbol] ?? null;
    currentMarket = m;
    currentSymbol = symbol;
    forecastDayIso = live?.forecastDay ?? null;

    paintHeader(symbol, m);
    paintPrediction(symbol, m, live);
    paintTrade(symbol, m);
    paintSmc(symbol, m);
    syncSmcControls();
    bindSmcControls();
    paintChart();
    watchChartSize();
    bindTimeframeButtons();

    // hourly candles pushed by the hourly workflow: redraw whenever a new snapshot arrives
    unsubLive = subscribeLiveHourly(symbol, (data) => {
      if (!$('price-chart') || currentSymbol !== symbol) { unsubLive?.(); return; }
      liveData = data;
      paintHeader(symbol, currentMarket);
      paintTradeStatus();
      paintChart();
    });

    // 15-minute candles (live_fifteen), pushed by the 15-minute workflow
    unsubFifteen = subscribeLiveFifteen(symbol, (data) => {
      if (!$('price-chart') || currentSymbol !== symbol) { unsubFifteen?.(); return; }
      liveFifteen = data;
      paintHeader(symbol, currentMarket);
      paintTradeStatus();
      paintChart();
    });
  } catch (err) {
    console.error('Could not load the market', err);
    if (!$('pred-title')) return;
    setText('pred-title', 'Forecast unavailable');
    setText('pred-sub', 'Could not load the latest forecast.');
  }
}