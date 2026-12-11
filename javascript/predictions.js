import { collection, query, orderBy, limit, getDocs, getDocFromServer, getDoc, setDoc, doc, onSnapshot } from 'firebase/firestore';
import { auth, onAuthStateChanged, db } from './firebase.js';

/* ---------- The markets the app supports ----------
   decimals : price precision shown everywhere (FX pairs need 5, the rest 2)
   weekends : trades every calendar day (Bitcoin), so weekend candles are real and the forecast day is simply tomorrow */
export const MARKETS = [
  { symbol: 'SPX',    name: 'S&P 500',         type: 'Index',     decimals: 2 },
  { symbol: 'NDX',    name: 'NASDAQ',          type: 'Index',     decimals: 2 },
  { symbol: 'DJI',    name: 'DOW JONES',       type: 'Index',     decimals: 2 },
  { symbol: 'XAUUSD', name: 'Gold',            type: 'Commodity', decimals: 2 },
  { symbol: 'EURUSD', name: 'EUR/USD',         type: 'FX',        decimals: 5 },
  { symbol: 'USDCAD', name: 'USD/CAD',         type: 'FX',        decimals: 5 },
  { symbol: 'USDCHF', name: 'USD/CHF',         type: 'FX',        decimals: 5 },
  { symbol: 'BTCUSD', name: 'Bitcoin',         type: 'Crypto',    decimals: 2, weekends: true },
];

/** Price decimals for a symbol (2 when unknown). */
export const decimalsOf = (symbol) => MARKETS.find((m) => m.symbol === symbol)?.decimals ?? 2;

/* ---------- Direction helpers ---------- */
const DIRECTIONS = {
  UP:            { key: 'up',   label: 'UP',            arrow: '▲' },
  DOWN:          { key: 'down', label: 'DOWN',          arrow: '▼' },
  CONSOLIDATION: { key: 'flat', label: 'CONSOLIDATION', arrow: '◆' },
};
const NO_FORECAST = { key: 'none', label: 'NO FORECAST', arrow: '' };

export const directionOf = (bias) =>
  DIRECTIONS[String(bias || '').toUpperCase()] || NO_FORECAST;

export function countDirections(data) {
  const counts = { up: 0, down: 0, flat: 0 };
  if (!data) return counts;
  for (const p of data.list) {
    if (p.dir in counts) counts[p.dir] += 1;
  }
  return counts;
}

/* ---------- Formatting ---------- */
const formatPrice = (n, dp = 2) =>
  typeof n === 'number'
    ? n.toLocaleString('en-US', { minimumFractionDigits: dp, maximumFractionDigits: dp })
    : '—';

export function formatChange(pct) {
  if (typeof pct !== 'number' || !Number.isFinite(pct)) return '—';
  const v = Math.round(pct * 100) / 100;
  return `${v < 0 ? '-' : '+'}${Math.abs(v).toFixed(2)}%`;
}

// dates are plain YYYY-MM-DD strings
const utc = (iso) => {
  const [y, m, d] = String(iso).split('-').map(Number);
  return new Date(Date.UTC(y, m - 1, d));
};

export const formatDay = (iso) =>
  iso
    ? utc(iso)
        .toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' })
        .replace(',', '')
    : '';

export const formatLong = (iso) =>
  iso
    ? utc(iso)
        .toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
        .replace(',', '')
    : '';

export const weekdayLong = (iso) =>
  iso ? utc(iso).toLocaleDateString('en-GB', { weekday: 'long', timeZone: 'UTC' }) : '';

// "18 Nov 2026"
export const formatDate = (iso) =>
  iso
    ? utc(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
    : '';


export function nextTradingDay(iso, weekends = false) {
  const dt = utc(iso);
  do {
    dt.setUTCDate(dt.getUTCDate() + 1);
  } while (!weekends && (dt.getUTCDay() === 0 || dt.getUTCDay() === 6));
  return dt.toISOString().slice(0, 10);
}

/* ---------- Shape the Firestore documents for the UI ---------- */

function previousClose(olderPredictions, symbol, closeDate) {
  for (const preds of olderPredictions) {
    const p = preds[symbol];
    if (p && typeof p.close === 'number' && p.date && p.date !== closeDate) return p.close;
  }
  return null;
}

// The zone the model's entry sits on (drawn on every chart so the entry is never "floating")
function normaliseEntryZone(z) {
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  if (!z || typeof z !== 'object' || !isNum(z.top) || !isNum(z.bottom) || !(z.top > z.bottom)) return null;
  return {
    top: z.top, bottom: z.bottom, kind: String(z.kind || ''), dir: z.dir === 'bear' ? 'bear' : 'bull',
    timeframe: z.timeframe || 'H1', strength: isNum(z.strength) ? z.strength : null,
  };
}

// The "trade" map the pipeline stores next to each prediction (entry, stop, target, risk/reward)
function normaliseTrade(t) {
  if (!t || typeof t !== 'object') return null;
  const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
  return {
    action: t.action ? String(t.action).toUpperCase() : null,
    conviction: t.conviction ?? null,
    entry: num(t.entry),
    stopLoss: num(t.stop_loss),
    takeProfit: num(t.take_profit),
    risk: num(t.risk),
    reward: num(t.reward),
    riskReward: num(t.risk_reward),
    entryType: t.entry_type ?? null,
    stopSource: t.stop_source ?? null,
    targetSource: t.target_source ?? null,
    entryZone: normaliseEntryZone(t.entry_zone),
    // evening update holding the earlier (New York) trade: same entry, `issuedAt` is when that trade was first issued
    holding: t.holding === true,
    heldFrom: t.held_from ?? null,
    issuedAt: typeof t.issued_utc === 'string' ? t.issued_utc : null,
    holdNote: t.hold_note ?? null,
    adjustments: Array.isArray(t.adjustments) ? t.adjustments.map(String) : [],
    refreshReason: t.refresh_reason ?? null,
  };
}

// The "smc" map the pipeline stores next to each prediction: chart drawings for the daily and H1
// charts (zones, liquidity levels, last structure break, sweeps). Anything malformed is dropped,
// and older documents without "smc" simply give null (the chart toggle is then disabled).
function normaliseSmcSet(s) {
  if (!s || typeof s !== 'object') return null;
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const list = (a, ok) => (Array.isArray(a) ? a.filter((x) => x && typeof x === 'object' && ok(x)) : []);
  return {
    zones: list(s.zones, (z) =>
      isNum(z.top) && isNum(z.bottom) && typeof z.start === 'string' &&
      (z.dir === 'bull' || z.dir === 'bear') && typeof z.kind === 'string'
    ).map((z) => ({
      kind: z.kind,
      dir: z.dir,
      top: z.top,
      bottom: z.bottom,
      start: z.start,
      touches: isNum(z.touches) ? z.touches : 0,
      age: isNum(z.age) ? z.age : 0,
      strength: isNum(z.strength) ? z.strength : null,
    })),
    levels: list(s.levels, (l) => isNum(l.price) && typeof l.start === 'string' && (l.type === 'bsl' || l.type === 'ssl')),
    structure: list(s.structure, (b) =>
      isNum(b.price) && typeof b.from === 'string' && typeof b.to === 'string' &&
      (b.dir === 'bull' || b.dir === 'bear') && typeof b.type === 'string'
    ),
    sweeps: list(s.sweeps, (w) => isNum(w.price) && typeof w.time === 'string' && (w.dir === 'bull' || w.dir === 'bear')),
  };
}

function normaliseSmc(smc) {
  if (!smc || typeof smc !== 'object') return null;
  return { daily: normaliseSmcSet(smc.daily), h1: normaliseSmcSet(smc.h1), m15: normaliseSmcSet(smc.m15) };
}


/* The day's forecasts. `dawn` is the 03:17 SAST daily forecast (data.predictions). The model's three updates
   (London open, New York open, 20:00 SAST) are stored next to it as data.updates.<slot>.predictions. */
export const SLOTS = [
  { key: 'dawn',    label: 'Asia',           short: 'Asia' },
  { key: 'london',  label: 'London open',    short: 'London' },
  { key: 'fxny',    label: 'FX New York open', short: 'FX NY' },
  { key: 'gold',    label: 'Gold open',      short: 'Gold' },
  { key: 'newyork', label: 'New York open',  short: 'New York' },
  { key: 'evening', label: 'Evening update', short: 'Evening' },
];
const UPDATE_KEYS = SLOTS.map((s) => s.key).filter((k) => k !== 'dawn');
const slotLabel = (k) => SLOTS.find((s) => s.key === k)?.label ?? k;
const slotShort = (k) => SLOTS.find((s) => s.key === k)?.short ?? k;
const toDate = (ts) => (ts?.toDate ? ts.toDate() : null);

function normalisePrevious(v) {
  if (!v || typeof v !== 'object') return null;
  const num = (x) => (typeof x === 'number' && Number.isFinite(x) ? x : null);
  return {
    slot: typeof v.slot === 'string' ? v.slot : null,
    bias: typeof v.bias === 'string' ? v.bias : null,
    movePct: num(v.move_pct),
    onTrack: typeof v.on_track === 'boolean' ? v.on_track : null,
    tradeStatus: typeof v.trade_status === 'string' ? v.trade_status : null,
    tradeR: num(v.trade_r),
    tradeAction: v.trade_action === 'LONG' || v.trade_action === 'SHORT' ? v.trade_action : null,
    tradeEntry: num(v.trade_entry),
  };
}

function normalise(docId, data, olderPredictions, multi = false) {
  const base = data.predictions || {};
  const updates = data.updates && typeof data.updates === 'object' ? data.updates : {};
  const raw = {};            // what each market shows: the daily forecast, or its newest update when `multi` is on
  const slotOf = {};
  const bySymbol = {};

  for (const m of MARKETS) {
    let p = base[m.symbol];
    const timeline = [];
    if (p) {
      timeline.push({
        slot: 'dawn', label: slotLabel('dawn'), short: slotShort('dawn'), bias: p.bias ?? null,
        confidence: typeof p.confidence === 'number' ? Math.round(p.confidence * 100) : null,
        at: toDate(data.generated_at), refined: false,
      });
    }
    let slot = { key: 'dawn', label: slotLabel('dawn'), at: toDate(data.generated_at), refined: false, previous: null };
    if (multi && p) {
      for (const k of UPDATE_KEYS) {
        const u = updates[k]?.predictions?.[m.symbol];
        if (!u || typeof u !== 'object') continue;
        const at = toDate(updates[k].generated_at);
        timeline.push({
          slot: k, label: slotLabel(k), short: slotShort(k), bias: u.bias ?? null,
          confidence: typeof u.confidence === 'number' ? Math.round(u.confidence * 100) : null,
          at, refined: Boolean(u.refined),
        });
        // newest update wins; the daily candles, close and date stay the daily run's
        p = { ...p, bias: u.bias, confidence: u.confidence, probabilities: u.probabilities, trade: u.trade,
              smc: u.smc ?? p.smc };
        slot = { key: k, label: slotLabel(k), at, refined: Boolean(u.refined), previous: normalisePrevious(u.previous) };
      }
    }
    raw[m.symbol] = p;
    slotOf[m.symbol] = { slot, timeline };
  }

  for (const m of MARKETS) {
    const p = raw[m.symbol];
    const direction = directionOf(p?.bias);
    const hasForecast = Boolean(p) && direction.key !== 'none';

    const confidence = typeof p?.confidence === 'number'
      ? Math.round(p.confidence * 100)
      : null;

    // Individual probabilities for all three market directions
    const probabilities = {
      up: typeof p?.probabilities?.UP === 'number'
        ? Math.round(p.probabilities.UP * 100)
        : null,

      down: typeof p?.probabilities?.DOWN === 'number'
        ? Math.round(p.probabilities.DOWN * 100)
        : null,

      consolidation: typeof p?.probabilities?.CONSOLIDATION === 'number'
        ? Math.round(p.probabilities.CONSOLIDATION * 100)
        : null,
    };

    const close = typeof p?.close === 'number' ? p.close : null;
    const closeDate = p?.date ?? null;

    let change = null;
    if (close !== null && closeDate) {
      const prev = previousClose(olderPredictions, m.symbol, closeDate);
      if (prev) change = (close / prev - 1) * 100;
    }

    bySymbol[m.symbol] = {
  ...m,
  sub: `${m.symbol} · ${m.type}`,
  hasForecast,
  bias: p?.bias ?? null,
  direction,
  dir: direction.key,
  confidence,
  probabilities,
  close,
  closeDate,
  trade: normaliseTrade(p?.trade),
  signals: Array.isArray(p?.signals) ? p.signals : [],
  smc: normaliseSmc(p?.smc),
  slot: slotOf[m.symbol].slot,            // which forecast of the day is showing ('dawn' | 'london' | 'newyork' | 'evening')
  timeline: slotOf[m.symbol].timeline,    // every forecast of the day so far (only the daily one when updates are off)
  candles: Array.isArray(p?.candles) ? p.candles : [],
  candlesH1: Array.isArray(p?.candlesH1) ? p.candlesH1 : [],
  change,
  price: formatPrice(close, m.decimals ?? 2),
  forecastDay: closeDate ? nextTradingDay(closeDate, Boolean(m.weekends)) : null,
  changeText: formatChange(change),
  label: hasForecast
    ? `${direction.arrow} ${direction.label}${confidence !== null ? ` ${confidence}%` : ''}`
    : 'No forecast',
};
  }

  // Bitcoin trades on weekends, so its close date can run ahead of the other markets'.
  // The page-wide "Forecasts for ..." day follows the weekday markets whenever any of them has data.
  const datesOf = (list) => list.map(m => raw[m.symbol]?.date).filter(Boolean).sort();
  const weekdayDates = datesOf(MARKETS.filter(m => !m.weekends));
  const closeDates = weekdayDates.length ? weekdayDates : datesOf(MARKETS);

  const closeDate = closeDates.length
    ? closeDates[closeDates.length - 1]
    : null;

  return {
    forecastDate: docId,
    forecastDay: closeDate ? nextTradingDay(closeDate) : docId,
    closeDate,
    generatedAt: data.generated_at?.toDate
      ? data.generated_at.toDate()
      : null,
    bySymbol,
    list: MARKETS.map(m => bySymbol[m.symbol]),
  };
}


/* ---------- Fetch the newest forecast documents ---------- */
// Firestore only answers signed-in users, so wait for Firebase to restore the session first.
const authReady = new Promise((resolve) => {
  const stop = onAuthStateChanged(auth, (user) => {
    stop();
    resolve(user);
  });
});

const CACHE_MS = 10 * 60 * 1000;
let cachedRaw = null;
let cachedAt = 0;
let inflight = null;

/* ---------- Forecast mode: one forecast a day, or the 03:17 forecast + three updates ----------
   The model produces every update regardless; this only decides what the user sees. Stored per user in
   users/<uid>.predictionUpdates and mirrored in localStorage so pages know instantly (and offline). */
const MODE_KEY = 'molina:predictionUpdates';
const MODE_DEFAULT = false;       // new users start on the single daily forecast

export function getPredictionMode() {
  try {
    const v = localStorage.getItem(MODE_KEY);
    return v === null ? MODE_DEFAULT : v === '1';
  } catch { return MODE_DEFAULT; }
}

function storeMode(on) {
  try { localStorage.setItem(MODE_KEY, on ? '1' : '0'); } catch { /* storage unavailable */ }
}

/** The saved setting from Firestore (also refreshes the local copy). Falls back to the local copy. */
export async function loadPredictionMode() {
  const user = await authReady;
  if (!user) return getPredictionMode();
  try {
    const snap = await getDoc(doc(db, 'users', user.uid));
    const v = snap.exists() ? snap.data()?.predictionUpdates : undefined;
    if (typeof v === 'boolean') { storeMode(v); return v; }
  } catch (err) {
    console.debug('Could not read the forecast setting', err);
  }
  return getPredictionMode();
}

/** Save the setting. Throws (and restores the old value) if it could not be saved. */
export async function setPredictionMode(on) {
  const before = getPredictionMode();
  storeMode(on);
  const user = auth.currentUser;
  if (!user) return;
  try {
    await setDoc(doc(db, 'users', user.uid), { predictionUpdates: Boolean(on) }, { merge: true });
  } catch (err) {
    storeMode(before);
    throw err;
  }
}

let modeLoaded = null;
const loadModeOnce = () => (modeLoaded ??= loadPredictionMode().catch(() => getPredictionMode()));

const shape = (r) => (r ? normalise(r.id, r.data, r.older, getPredictionMode()) : null);

export function fetchLatestPredictions({ force = false } = {}) {
  if (cachedRaw && !force && Date.now() - cachedAt < CACHE_MS) return Promise.resolve(shape(cachedRaw));

  if (!inflight) {
    inflight = (async () => {
      await authReady;
      await loadModeOnce();

      const q = query(collection(db, 'daily_predictions'), orderBy('generated_at', 'desc'), limit(5));
      const snap = await getDocs(q);
      if (snap.empty) return null;

      const [latest, ...older] = snap.docs;
      cachedRaw = {
        id: latest.id,
        data: latest.data(),
        older: older.map((d) => d.data().predictions || {}),
      };
      cachedAt = Date.now();
      return cachedRaw;
    })().finally(() => {
      inflight = null;
    });
  }
  return inflight.then(shape);
}

/* ---------- Live hourly candles ---------- */
// live_hourly/latest is rewritten every hour by the "Hourly Live Candles" workflow (no model run).
// shape: { symbols: { SPX: { source, fetched_at, candles: [{time, open, high, low, close, partial}] } }, updated_at }
function normaliseLive(data, symbol) {
  const s = data?.symbols?.[symbol];
  if (!s || !Array.isArray(s.candles)) return null;
  const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
  const candles = s.candles
    .map((c) => ({
      time: typeof c?.time === 'string' ? c.time : null,
      open: num(c?.open), high: num(c?.high), low: num(c?.low), close: num(c?.close),
      partial: Boolean(c?.partial),
    }))
    .filter((c) => c.time && c.open !== null && c.high !== null && c.low !== null && c.close !== null);
  if (!candles.length) return null;
  return {
    candles,
    source: s.source ?? null,
    fetchedAt: typeof s.fetched_at === 'string' ? s.fetched_at : null,
    updatedAt: data.updated_at?.toDate ? data.updated_at.toDate() : null,
  };
}

/*
 * One live feed (live_hourly / live_fifteen) for one symbol.
 *
 * A plain onSnapshot goes quiet in a few real situations: a phone or laptop that slept, a background
 * tab the browser froze, a dropped network, a websocket a proxy closed. The page then keeps the old
 * candle until it is reloaded. So on top of the listener this:
 *   - re-reads the document from the server when the tab becomes visible again / the network is back,
 *   - restarts the listener if the page was restored from the back-forward cache,
 *   - runs a watchdog: if the feed is overdue (the workflow should have written by now) it polls the
 *     server every 30 s until something new arrives,
 *   - only calls onData when the document actually changed (same updated_at = no repaint).
 */
const FEED_CADENCE_MS = { live_hourly: 60 * 60 * 1000, live_fifteen: 15 * 60 * 1000 };
const OVERDUE_GRACE_MS = 90 * 1000;     // workflow runtime + cron-job.org jitter
const WATCHDOG_MS = 30 * 1000;

function subscribeLive(collectionName, symbol, onData, onError) {
  const ref = () => doc(db, collectionName, 'latest');
  const cadence = FEED_CADENCE_MS[collectionName] ?? 15 * 60 * 1000;
  let stopped = false;
  let unsub = null;
  let timer = null;
  let lastStamp = null;      // updated_at (ms) of the last snapshot delivered, or 'none'
  let lastSeen = Date.now(); // when we last heard from the server

  const stampOf = (snap) => {
    if (!snap.exists()) return 'none';
    const u = snap.data()?.updated_at;
    return u?.toMillis ? u.toMillis() : 'unknown';
  };

  const deliver = (snap) => {
    if (stopped) return;
    lastSeen = Date.now();
    const stamp = stampOf(snap);
    if (stamp !== 'unknown' && stamp === lastStamp) return;     // nothing new
    lastStamp = stamp;
    onData(snap.exists() ? normaliseLive(snap.data(), symbol) : null);
  };

  const listen = () => {
    if (stopped || unsub) return;
    unsub = onSnapshot(
      ref(),
      (snap) => deliver(snap),
      (err) => {
        console.warn(`Live feed unavailable (${collectionName})`, err);
        unsub = null;                                            // allow a restart on the next wake-up
        onError?.(err);
      }
    );
  };

  const restart = () => {
    if (unsub) { unsub(); unsub = null; }
    listen();
  };

  // one direct server read: bypasses a silently dead listener and the local cache
  const pull = async () => {
    if (stopped) return;
    try {
      const snap = await getDocFromServer(ref());
      deliver(snap);
    } catch (err) {
      console.debug(`Live feed pull failed (${collectionName})`, err);
    }
  };

  const wake = () => {
    if (stopped || document.visibilityState === 'hidden') return;
    restart();
    pull();
  };

  const watchdog = () => {
    if (stopped || document.visibilityState === 'hidden') return;
    const stampMs = typeof lastStamp === 'number' ? lastStamp : lastSeen;
    if (Date.now() - stampMs > cadence + OVERDUE_GRACE_MS) pull();
  };

  const onVisibility = () => { if (document.visibilityState === 'visible') wake(); };
  const onPageShow = (e) => { if (e.persisted) wake(); };

  authReady.then(() => {
    if (stopped) return;
    listen();
    pull();
    timer = setInterval(watchdog, WATCHDOG_MS);
    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('pageshow', onPageShow);
    window.addEventListener('online', wake);
  });

  return () => {
    stopped = true;
    if (unsub) unsub();
    unsub = null;
    clearInterval(timer);
    document.removeEventListener('visibilitychange', onVisibility);
    window.removeEventListener('pageshow', onPageShow);
    window.removeEventListener('online', wake);
  };
}

/** Calls onData(liveOrNull) now and after every hourly update. Returns an unsubscribe function. */
export const subscribeLiveHourly = (symbol, onData, onError) => subscribeLive('live_hourly', symbol, onData, onError);

/** Same, for the 15-minute feed (live_fifteen/latest, rewritten every 15 minutes). */
export const subscribeLiveFifteen = (symbol, onData, onError) => subscribeLive('live_fifteen', symbol, onData, onError);


/* ---------- "Markets in this story" (article page) ----------
 * Reads the open article (#article-title / #article-body / #article-tag), works out which of our markets it
 * is about, and fills the .art-mkts list with each market's forecast. It wires itself up: it watches the
 * page for an article being opened or changed, so the article loader does not need to call anything.
 * Clicking a row opens that market on the Markets page. */
const ARTICLE_TOPICS = {
  SPX:    [/\bs&p\b/i, /\bs&amp;p\b/i, /\bsp ?500\b/i, /\bwall street\b/i, /\bstock market\b/i, /\bequit(?:y|ies)\b/i, /\bus stocks\b/i, /\bstocks?\b/i, /\bshares\b/i],
  NDX:    [/\bnasdaq\b/i, /\btech stocks?\b/i, /\bbig tech\b/i, /\bnvidia\b/i, /\bapple\b/i, /\bmicrosoft\b/i, /\balphabet\b/i, /\bgoogle\b/i, /\bamazon\b/i, /\bmeta\b/i, /\btesla\b/i, /\bsemiconductors?\b/i, /\bchips?\b/i, /\bartificial intelligence\b/i, /\bAI\b/, /\bopenai\b/i, /\bsoftware\b/i],
  DJI:    [/\bdow\b/i, /\bdow jones\b/i, /\bblue[- ]chips?\b/i, /\bdjia\b/i],
  XAUUSD: [/\bgold\b/i, /\bbullion\b/i, /\bsafe[- ]haven\b/i, /\bprecious metals?\b/i, /\bfederal reserve\b/i, /\bthe fed\b/i, /\bpowell\b/i, /\btreasur(?:y|ies)\b/i, /\byields?\b/i, /\binflation\b/i, /\binterest rates?\b/i, /\brate (?:cut|hike)s?\b/i],
  EURUSD: [/\beuro\b/i, /\beurozone\b/i, /\becb\b/i, /\beuropean central bank\b/i, /\blagarde\b/i, /\beur\/usd\b/i, /\beuropean union\b/i, /\bdollar\b/i, /\bdxy\b/i, /\bgreenback\b/i],
  USDCAD: [/\bcanad(?:a|ian)\b/i, /\bloonie\b/i, /\bbank of canada\b/i, /\boil\b/i, /\bcrude\b/i, /\bopec\b/i, /\busd\/cad\b/i],
  USDCHF: [/\bswiss\b/i, /\bswitzerland\b/i, /\bfranc\b/i, /\bsnb\b/i, /\busd\/chf\b/i],
  BTCUSD: [/\bbitcoin\b/i, /\bbtc\b/i, /\bcrypto(?:currenc(?:y|ies))?\b/i, /\bethereum\b/i, /\bstablecoins?\b/i, /\bcoinbase\b/i, /\bbinance\b/i, /\bblockchain\b/i],
};
// broad macro stories move the big three even when no single market is named
const ARTICLE_MACRO = [/\brecession\b/i, /\beconom(?:y|ic)\b/i, /\bjobs report\b/i, /\bpayrolls?\b/i, /\bunemployment\b/i, /\bgdp\b/i, /\bcentral banks?\b/i, /\bmarkets?\b/i, /\binvestors?\b/i, /\bgeopolitic/i];
const ARTICLE_MACRO_SYMBOLS = ['SPX', 'XAUUSD', 'EURUSD'];
const ARTICLE_FALLBACK = { tech: ['NDX', 'SPX'], finance: ['SPX', 'XAUUSD', 'EURUSD'], markets: ['SPX', 'XAUUSD', 'EURUSD'] };
const ARTICLE_MAX = 4;

export function marketsForArticle({ title = '', text = '', category = '' } = {}) {
  const known = new Set(MARKETS.map((m) => m.symbol));
  const score = {};
  for (const [sym, pats] of Object.entries(ARTICLE_TOPICS)) {
    if (!known.has(sym)) continue;
    let s = 0;
    for (const re of pats) {
      if (re.test(title)) s += 3;
      if (re.test(text)) s += 1;
    }
    if (s) score[sym] = s;
  }
  let ranked = Object.entries(score).sort((a, b) => b[1] - a[1]).map(([sym]) => sym);
  let matched = ranked.length > 0;
  if (!matched && ARTICLE_MACRO.some((re) => re.test(title) || re.test(text))) {
    ranked = ARTICLE_MACRO_SYMBOLS.filter((s) => known.has(s));
    matched = true;
  }
  if (!ranked.length) {
    ranked = (ARTICLE_FALLBACK[String(category).toLowerCase()] || ARTICLE_FALLBACK.markets).filter((s) => known.has(s));
    matched = false;
  }
  return { symbols: ranked.slice(0, ARTICLE_MAX), matched };
}

const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function articleMarketRow(m) {
  const chgCls = m.change == null || Math.abs(m.change) < 0.1 ? '' : m.change > 0 ? ' art-mkts__chg--up' : ' art-mkts__chg--down';
  const dirCls = m.dir === 'up' || m.dir === 'down' ? ` art-dir--${m.dir}` : m.dir === 'flat' ? ' art-dir--flat' : '';
  return `
    <li>
      <a href="#markets" data-art-market="${m.symbol}">
        <span>
          <strong class="art-mkts__name">${escapeHtml(m.name)}</strong>
          <span class="art-mkts__chg${chgCls}">${m.changeText}</span>
        </span>
        <span class="art-dir${dirCls}">${m.label}</span>
      </a>
    </li>`;
}

let artSig = '';
let artRun = 0;

async function paintArticleMarkets() {
  const titleEl = document.getElementById('article-title');
  const list = document.querySelector('.art-mkts');
  if (!titleEl || !list) return;
  const title = titleEl.textContent.trim();
  if (!title || title === 'Loading…' || title === 'Article not found') return;
  const text = document.getElementById('article-body')?.textContent ?? '';
  const category = document.getElementById('article-tag')?.textContent ?? '';
  const sig = `${title}|${text.length}|${category}`;
  if (sig === artSig) return;
  artSig = sig;
  const run = ++artRun;

  const { symbols, matched } = marketsForArticle({ title, text, category });
  const sub = list.closest('section')?.querySelector('.article-card__sub');
  let data = null;
  try { data = await fetchLatestPredictions(); } catch { data = null; }
  if (run !== artRun) return;                              // a newer article opened meanwhile

  if (!data || !symbols.length) {
    list.innerHTML = '<li><p class="muted-light">Forecasts are not available right now.</p></li>';
    if (sub) sub.textContent = '';
    return;
  }
  list.innerHTML = symbols.map((s) => data.bySymbol[s]).filter(Boolean).map(articleMarketRow).join('');
  if (sub) {
    const day = data.forecastDay ? formatDay(data.forecastDay) : '';
    sub.textContent = `${matched ? 'Forecasts' : 'General market forecasts'}${day ? ` for ${day}` : ''}`;
  }
}

if (typeof document !== 'undefined') {
  let frame = 0;
  const schedule = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(paintArticleMarkets); };
  const start = () => {
    new MutationObserver(schedule).observe(document.body, { childList: true, subtree: true, characterData: true });
    window.addEventListener('hashchange', () => { artSig = ''; schedule(); });
    document.addEventListener('click', (e) => {
      const a = e.target.closest?.('[data-art-market]');
      if (a) { try { sessionStorage.setItem('molina:market', a.dataset.artMarket); } catch { /* storage unavailable */ } }
    });
    schedule();
  };
  if (document.body) start(); else document.addEventListener('DOMContentLoaded', start);
}