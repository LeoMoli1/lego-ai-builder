const CACHE = 'lego-ai-builder-v3';
const CORE = ['./', './manifest.webmanifest', './icons/icon.svg'];

self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE)
      .then(cache => cache.addAll(CORE))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(key => key !== CACHE).map(key => caches.delete(key))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', event => {
  const request = event.request;
  if (request.method !== 'GET' || new URL(request.url).origin !== self.location.origin) return;

  event.respondWith(
    caches.match(request).then(cached => {
      if (cached) return cached;
      return fetch(request).then(response => {
        if (response.ok) {
          const copy = response.clone();
          event.waitUntil(caches.open(CACHE).then(cache => cache.put(request, copy)).catch(() => undefined));
        }
        return response;
      }).catch(() => {
        // Only navigations may fall back to the app shell. Returning HTML for a
        // missing ONNX/JSON/JS asset would hide the real offline failure.
        if (request.mode === 'navigate') {
          return caches.match('./').then(fallback => fallback || Response.error());
        }
        return Response.error();
      });
    })
  );
});
