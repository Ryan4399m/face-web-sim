import { defineConfig } from 'vitest/config';

// base './' keeps every asset URL relative, so dist/ works unchanged on
// GitHub Pages (https://<user>.github.io/<repo>/) or any folder on a lab server.
export default defineConfig({
  base: './',
  worker: { format: 'es' },
  build: { target: 'es2022' },
  // the simulation tests take 1-6 s on a laptop and up to ~2x that on a shared CI
  // runner; vitest's 5 s default made the main-branch runs fail at random (Dec 9)
  // setup.ts: the worker answers vitest between tests
  test: { testTimeout: 60_000, setupFiles: ['./test/setup.ts'] },
});
