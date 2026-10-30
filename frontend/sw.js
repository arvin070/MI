/* Offline Drive service worker.
   Precaches the whole console so an installed Home Screen app opens with no
   network at all -- which is the only honest way to ship this particular app to
   iPhone without a Mac. Cache-first with no network fallback: there is nothing
   to fall back to, and silently reaching for a server would break the premise. */

const VERSION = 'offline-drive-v2';
const SHELL = [
  './', './index.html', './app.css', './app.js', './live.js', './manifest.webmanifest',
  './icons/icon-180.png', './icons/icon-192.png', './icons/icon-512.png',
  './icons/maskable-512.png',
  './data/gate.json', './data/status.json', './data/live.json',
  './data/trips.json', './data/regions.json', './data/route.json',
  './data/measured.json', './data/meta.json'
];

self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(VERSION)
      .then(c => c.addAll(SHELL))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => k !== VERSION).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET') return;
  e.respondWith(
    caches.match(e.request, { ignoreSearch: true }).then(hit => {
      if (hit) return hit;
      // Same-origin miss: try once, and cache it so the next cold start works.
      return fetch(e.request).then(res => {
        if (res && res.ok && new URL(e.request.url).origin === self.location.origin) {
          const copy = res.clone();
          caches.open(VERSION).then(c => c.put(e.request, copy));
        }
        return res;
      }).catch(() => new Response(
        'Offline and not cached.', { status: 504, headers: { 'Content-Type': 'text/plain' } }));
    })
  );
});
