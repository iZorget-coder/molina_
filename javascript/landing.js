// Fills the three example chips on the home page with the previous day's real call (Firestore landing/summary).
// The static chips stay if it can't load.
import { db } from './firebase.js';
import { doc, getDoc } from 'firebase/firestore';

const LABEL = {
  UP: ['signal-up', '\u25B2', 'UP'],
  DOWN: ['signal-down', '\u25BC', 'DOWN'],
  CONSOLIDATION: ['signal-neutral', '\u25C6', 'CONSOLIDATION']
};

(async () => {
  try {
    const snap = await getDoc(doc(db, 'landing', 'summary'));
    if (!snap.exists()) return;

    const { markets = {}, date } = snap.data();
    const box = document.querySelector('[data-landing-signals]');
    if (!box) return;

    const chips = [];
    for (const key of ['SPX', 'NDX', 'DJI']) {
      const m = markets[key];
      const l = m && LABEL[m.bias];
      if (!l || typeof m.confidence !== 'number') continue;

      const el = document.createElement('div');
      el.className = 'signal ' + l[0];
      el.innerHTML = '<span></span><span class="signal-arrow"></span><strong></strong>';
      el.children[0].textContent = key;
      el.children[1].textContent = l[1];
      el.children[2].textContent = l[2] + ' ' + Math.round(m.confidence * 100) + '%';
      chips.push(el);
    }

    if (!chips.length) return;
    box.replaceChildren(...chips);
    if (date) box.title = 'Previous trading day\u2019s forecast (' + date + ')';
  } catch (err) {
    console.warn('Landing forecasts unavailable', err);
  }
})();