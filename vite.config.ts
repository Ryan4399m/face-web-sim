import { defineConfig } from 'vite';

// base './' keeps every asset URL relative, so dist/ works unchanged on
// GitHub Pages (https://<user>.github.io/<repo>/) or any folder on a lab server.
export default defineConfig({
  base: './',
  worker: { format: 'es' },
  build: { target: 'es2022' },
});
