// The solver tests keep the test worker's thread busy, and tests that follow each other without waiting never let it read
// vitest's answers. After 60 s vitest then reports 'Timeout calling "onTaskUpdate"' and the run fails with every test
// passed (test/speech.test.ts took 62 s on GitHub on Dec 31). One turn of the event loop after each test prevents that.
import { afterEach } from 'vitest';
afterEach(() => new Promise<void>((done) => { setTimeout(() => setImmediate(done), 0); }));
