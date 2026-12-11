// One-Euro filter (Casiez, Roussel & Vogel, CHI 2012): a low-pass filter whose cutoff
// rises with speed, so a still face does not jitter and fast motion is not lagged.
// cutoff = minCutoff + beta * |dx/dt| (Hz); dCutoff smooths the derivative.

export class OneEuro {
  private x?: number;
  private dx = 0;
  private t?: number;
  constructor(public minCutoff = 1.0, public beta = 0.3, public dCutoff = 1.0) {}

  private static alpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  /** filter sample v taken at time t (s) */
  filter(v: number, t: number): number {
    if (this.x === undefined || this.t === undefined || t <= this.t) {
      this.x = v; this.t = t; this.dx = 0;
      return v;
    }
    const dt = t - this.t;
    this.t = t;
    const d = (v - this.x) / dt;
    this.dx += OneEuro.alpha(this.dCutoff, dt) * (d - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += OneEuro.alpha(cutoff, dt) * (v - this.x);
    return this.x;
  }
}
