/** Telemetry & A/B benchmark HUD with FPS sampling for the benchmark report. */

export interface HudData {
  corridorId: string;
  trackType: string;
  state: string;
  altitudeM: number;
  distanceM: number;
  sM: number | null;
  lengthM: number;
  chunks: string[];
  splats: number;
  clip: boolean;
  opacity: number;
  warning?: string;
  speedKmh?: number;
}

export class FpsMeter {
  private frames: number[] = [];
  private last = performance.now();

  tick(): void {
    const now = performance.now();
    this.frames.push(now - this.last);
    this.last = now;
    if (this.frames.length > 240) this.frames.shift();
  }

  /** Median frame time over the last ~4 s at 60 FPS. */
  get frameMs(): number {
    if (!this.frames.length) return 0;
    const s = [...this.frames].sort((a, b) => a - b);
    return s[s.length >> 1];
  }

  get fps(): number {
    return this.frameMs > 0 ? 1000 / this.frameMs : 0;
  }
}

export class Hud {
  private readonly el: HTMLElement;
  private lastRender = 0;
  /** FPS samples collected while in STREET_RAIL, for "Copy metrics". */
  readonly railFps: number[] = [];

  constructor(parent: HTMLElement, private readonly fps: FpsMeter) {
    this.el = Object.assign(document.createElement("div"), { className: "panel hud" });
    parent.append(this.el);
  }

  update(d: HudData): void {
    const now = performance.now();
    if (d.state === "STREET_RAIL" && now - this.lastRender > 0) this.railFps.push(this.fps.fps);
    if (this.railFps.length > 5000) this.railFps.splice(0, 1000);
    if (now - this.lastRender < 200) return;
    this.lastRender = now;
    const row = (k: string, v: string) => `<div><span>${k}</span><b>${v}</b></div>`;
    this.el.innerHTML = [
      row("Corridor", `${d.corridorId}`),
      row("Track", d.trackType === "equirectangular_360" ? "360_RIG" : "REGULAR"),
      row("FPS", `${this.fps.fps.toFixed(0)} (${this.fps.frameMs.toFixed(1)} ms)`),
      row("State", d.state),
      row("Altitude", `${d.altitudeM.toFixed(1)} m`),
      row("Distance to path", `${d.distanceM.toFixed(1)} m`),
      row("Along corridor", d.sM === null ? "–" : `${d.sM.toFixed(1)} / ${d.lengthM.toFixed(0)} m`),
      row("Active chunks", d.chunks.join(", ") || "–"),
      row("Loaded splats", d.splats.toLocaleString()),
      row("Splat opacity", d.opacity.toFixed(2)),
      row("Tiles clip", d.clip ? "on" : "off"),
      d.speedKmh !== undefined ? row("Speed", `${d.speedKmh.toFixed(0)} km/h`) : "",
      d.warning ? `<div class="warn">${d.warning}</div>` : "",
    ].join("");
  }

  medianRailFps(): number | null {
    if (!this.railFps.length) return null;
    const s = [...this.railFps].sort((a, b) => a - b);
    return s[s.length >> 1];
  }
}
