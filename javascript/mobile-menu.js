// mobile-menu.js — hamburger menu for phones (replaces the bottom navigation).
// Builds the menu from the desktop nav links already on the page, so it never goes out of date.
// Load once, e.g. in app.html:  <script type="module" src="../javascript/mobile-menu.js"></script>

const MOBILE = window.matchMedia('(max-width: 800px)');
const ICON_MENU  = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/></svg>';
const ICON_CLOSE = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><line x1="6" y1="6" x2="18" y2="18"/><line x1="18" y1="6" x2="6" y2="18"/></svg>';

const ICON_INFO  = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><line x1="12" y1="11" x2="12" y2="16.5"/><circle cx="12" cy="7.8" r="0.6" fill="currentColor"/></svg>';

let btn, drawer, backdrop;

function navLinks() {
  return [...document.querySelectorAll('.topbar .nav a, #nav-container .nav a')]
    .filter((a, i, all) => all.findIndex(b => b.getAttribute('href') === a.getAttribute('href')) === i);
}

function build() {
  const links = navLinks();
  if (!links.length) return false;

  drawer = document.createElement('nav');
  drawer.className = 'mm-drawer';
  drawer.id = 'mm-drawer';
  drawer.setAttribute('aria-label', 'Menu');
  drawer.innerHTML =
    '<div class="mm-drawer__head"><span>Menu</span>' +
    '<button type="button" class="mm-btn" style="margin:0" aria-label="Close menu" data-mm-close>' + ICON_CLOSE + '</button></div>' +
    '<div class="mm-drawer__links"></div>';
  const box = drawer.querySelector('.mm-drawer__links');
  const isAbout = src => /#about$/.test(src.getAttribute('href') || '');
  [...links.filter(l => !isAbout(l)), ...links.filter(isAbout)].forEach(src => {   // About always goes last
    const a = document.createElement('a');
    a.href = src.getAttribute('href');
    a.dataset.href = a.getAttribute('href');
    if (isAbout(src)) {
      const rule = document.createElement('div');          // divider, pushes About to the bottom of the drawer
      rule.className = 'mm-divider';
      rule.setAttribute('role', 'separator');
      box.appendChild(rule);
      a.classList.add('mm-about');
      a.innerHTML = ICON_INFO + '<span></span>';
      a.querySelector('span').textContent = src.textContent.trim();
    } else {
      a.textContent = src.textContent.trim();
    }
    box.appendChild(a);
  });

  backdrop = document.createElement('div');
  backdrop.className = 'mm-backdrop';

  btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'mm-btn';
  btn.id = 'mm-open';
  btn.setAttribute('aria-label', 'Open menu');
  btn.setAttribute('aria-controls', 'mm-drawer');
  btn.setAttribute('aria-expanded', 'false');
  btn.innerHTML = ICON_MENU;

  const host = document.querySelector('.topbar__right') || document.querySelector('.topbar');
  if (host) host.appendChild(btn);
  else { btn.classList.add('mm-btn--float'); document.body.appendChild(btn); }

  document.body.append(backdrop, drawer);

  btn.addEventListener('click', () => toggle(true));
  backdrop.addEventListener('click', () => toggle(false));
  drawer.addEventListener('click', e => {
    if (e.target.closest('[data-mm-close]') || e.target.closest('.mm-drawer__links a')) toggle(false);
  });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') toggle(false); });
  window.addEventListener('hashchange', () => { toggle(false); markActive(); });
  MOBILE.addEventListener('change', e => { if (!e.matches) toggle(false); });
  markActive();
  return true;
}

function toggle(open) {
  document.body.classList.toggle('mm-open', open);
  btn?.setAttribute('aria-expanded', String(open));
}

function markActive() {
  const here = location.hash || '#dashboard';
  drawer?.querySelectorAll('.mm-drawer__links a').forEach(a => {
    const h = a.dataset.href;
    a.classList.toggle('is-active', h === here || (h.startsWith('#') && here.startsWith(h + '/')));
  });
}

// The nav is rendered by nav.js after load: wait until its links exist, then build once.
function start() {
  if (build()) return;
  const mo = new MutationObserver(() => { if (build()) mo.disconnect(); });
  mo.observe(document.body, { childList: true, subtree: true });
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();