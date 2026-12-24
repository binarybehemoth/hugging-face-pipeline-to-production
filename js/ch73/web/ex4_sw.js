// Exercise 4: a service worker that keeps the page's own files, so that
// a reload works with the network cut (the model and the engine are
// already kept by Transformers.js in the Cache API).
const CACHE = "router-page-v1";
const FILES = ["./", "./index.html", "./app.js",
               "./lib/transformers.min.js"];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)));
  self.skipWaiting();
});
self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});
self.addEventListener("fetch", (event) => {
  event.respondWith(caches.match(event.request)
    .then((hit) => hit || fetch(event.request)));
});
