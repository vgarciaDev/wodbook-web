// Service worker de WodBook: hace que la app se abra sin cobertura.
//
// Con conexión, siempre pide la última versión y guarda una copia. Sin
// conexión (o si la red tarda demasiado), usa la copia. Aquí solo hay ficheros
// de la app: tus WODs están en la base de datos del navegador.
const CACHE = 'wodbook-app-v1';
const KEEP = [CACHE, 'wod-images']; // wod-images: tus capturas, no tocar
const SLOW_NETWORK_MS = 4000;

// Lo que quizá no se haya usado aún la primera vez que abres la app.
const EXTRA = [
  './',
  'drift_worker.js',
  'sqlite3.wasm',
  'assets/assets/sounds/tick.wav',
  'assets/assets/sounds/go.wav',
  'assets/assets/sounds/finish.wav',
];

self.addEventListener('install', () => self.skipWaiting());

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    for (const name of await caches.keys()) {
      if (name.startsWith('wodbook-') && !KEEP.includes(name)) {
        await caches.delete(name);
      }
    }
    await self.clients.claim();
  })());
});

self.addEventListener('message', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    const urls = [...EXTRA, ...event.data].map((u) => new URL(u, registration.scope));
    await Promise.all(urls.filter(isOurs).map(async (url) => {
      if (await cache.match(url)) return;
      // Uno que falle no debe impedir guardar los demás.
      await cache.add(url).catch(() => {});
    }));
  })());
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET' || !isOurs(new URL(request.url))) return;
  event.respondWith(
    request.url.includes('/ocr/v1/') ? cacheFirst(request) : networkFirst(event));
});

function isOurs(url) {
  return url.href.startsWith(registration.scope);
}

// El lector de texto (28 MB) no cambia nunca: se baja una vez y ya está.
async function cacheFirst(request) {
  const cache = await caches.open(CACHE);
  const saved = await cache.match(request.url);
  if (saved) return saved;
  const response = await fetch(request.url);
  if (response.ok) await cache.put(request.url, response.clone());
  return response;
}

async function networkFirst(event) {
  const { request } = event;
  const cache = await caches.open(CACHE);
  // no-cache = pregunta al servidor si ha cambiado (si no, no lo descarga).
  const network = fetch(request.url, { cache: 'no-cache' }).then(async (response) => {
    if (response.ok) await cache.put(request.url, response.clone());
    return response;
  });
  event.waitUntil(network.catch(() => {}));

  // Al abrir la app da igual lo que vaya detrás de "?" en la dirección.
  const saved = await cache.match(request.url, {
    ignoreSearch: request.mode === 'navigate',
  });
  if (!saved) return network;
  const timeout = new Promise((resolve) =>
    setTimeout(() => resolve(saved), SLOW_NETWORK_MS));
  return Promise.race([network.catch(() => saved), timeout]);
}
