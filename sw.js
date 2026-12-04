// Offline-first service worker.
// The app always runs from the copy saved on this phone. A new version is downloaded in the background
// when the browser checks for one, but it is only switched in when the user presses 「更新する」 in the app.
const VERSION = '2026.12.05';
const APP = 'kakeibo-app-';            // one cache per app version
const META = 'kakeibo-meta';           // remembers which version the user is on
const SHARE = 'kakeibo-share';         // files received from the Android share sheet
const SHELL = ['./', './index.html', './app.js', './theme.js', './manifest.webmanifest', './icon-192.png', './icon-512.png', './icon-maskable.png'];

let current = null;
async function getCurrent() {
  if (current) return current;
  const r = await (await caches.open(META)).match('./__current');
  current = r ? await r.text() : null;
  return current;
}
async function setCurrent(v) {
  await (await caches.open(META)).put('./__current', new Response(v));
  current = v;
}
async function cleanup() {
  const keep = new Set([META, SHARE, APP + VERSION, APP + (await getCurrent())]);
  for (const k of await caches.keys()) if (!keep.has(k)) await caches.delete(k);
}

self.addEventListener('install', e => {
  e.waitUntil((async () => {
    const c = await caches.open(APP + VERSION);
    await c.addAll(SHELL.map(u => new Request(u, { cache: 'reload' })));
    if (!(await getCurrent())) await setCurrent(VERSION);   // first install: use this version
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => { await cleanup(); await self.clients.claim(); })());
});

self.addEventListener('message', e => {
  const port = e.ports && e.ports[0];
  if (!port || !e.data) return;
  e.waitUntil((async () => {
    if (e.data.type === 'STATUS') port.postMessage({ current: await getCurrent(), latest: VERSION });
    if (e.data.type === 'APPLY') {
      if (await caches.has(APP + VERSION)) { await setCurrent(VERSION); await cleanup(); port.postMessage({ ok: true }); }
      else port.postMessage({ ok: false });
    }
  })());
});

self.addEventListener('fetch', e => {
  const r = e.request;
  const u = new URL(r.url);
  if (u.origin !== location.origin) return;   // nothing outside this site is used (and the page's CSP blocks it)

  // Android share sheet: keep the shared CSV files, then open the app to import them
  if (r.method === 'POST' && u.pathname.endsWith('/share')) {
    e.respondWith((async () => {
      const fd = await r.formData();
      const files = fd.getAll('csv').filter(f => f && typeof f !== 'string' && f.size <= 5 * 1024 * 1024);
      const c = await caches.open(SHARE);
      await Promise.all(files.map((f, i) => c.put('./shared-' + Date.now() + '-' + i,
        new Response(f, { headers: { 'x-name': encodeURIComponent(f.name || 'shared.csv') } }))));
      return Response.redirect('./?shared=' + files.length, 303);
    })());
    return;
  }
  if (r.method !== 'GET') return;

  // App files: always from the saved copy of the version the user is on
  e.respondWith((async () => {
    const c = await caches.open(APP + ((await getCurrent()) || VERSION));
    const hit = r.mode === 'navigate'
      ? await c.match('./index.html')
      : await c.match(r, { ignoreSearch: true });
    return hit || fetch(r);
  })());
});
