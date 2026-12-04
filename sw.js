const V = 'kakeibo-v4';
const SHELL = ['./', './index.html', './manifest.webmanifest', './icon-192.png', './icon-512.png', './icon-maskable.png'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(V).then(c => c.addAll(SHELL)));
  self.skipWaiting();
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys()
      .then(ks => Promise.all(ks.filter(k => k.startsWith('kakeibo-v') && k !== V).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', e => {
  const r = e.request;
  const u = new URL(r.url);

  // Android share sheet: keep the shared CSV files, then open the app to import them
  if (r.method === 'POST' && u.origin === location.origin && u.pathname.endsWith('/share')) {
    e.respondWith((async () => {
      const fd = await r.formData();
      const files = fd.getAll('csv').filter(f => f && typeof f !== 'string');
      const c = await caches.open('kakeibo-share');
      await Promise.all(files.map((f, i) => c.put('./shared-' + Date.now() + '-' + i,
        new Response(f, { headers: { 'x-name': encodeURIComponent(f.name || 'shared.csv') } }))));
      return Response.redirect('./?shared=' + files.length, 303);
    })());
    return;
  }
  if (r.method !== 'GET') return;

  // App files: always ask GitHub for the newest version (skipping the browser's HTTP cache), use the saved copy when offline
  if (u.origin === location.origin) {
    e.respondWith(
      fetch(r.url, { cache: 'no-cache', credentials: 'same-origin' }).then(res => {
        if (res.ok) { const cp = res.clone(); caches.open(V).then(c => c.put(r, cp)); }
        return res;
      }).catch(() => caches.match(r, { ignoreSearch: true }).then(m => m || caches.match('./index.html')))
    );
    return;
  }

  // Google Fonts: cache first
  if (u.hostname === 'fonts.googleapis.com' || u.hostname === 'fonts.gstatic.com') {
    e.respondWith(caches.open('kakeibo-fonts').then(c => c.match(r).then(m => m || fetch(r).then(res => { c.put(r, res.clone()); return res; }))));
  }
});
