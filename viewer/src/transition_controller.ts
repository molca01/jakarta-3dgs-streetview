/**
 * Map <-> street state machine (docs/01 section 4, docs/03 section 2B).
 * Pure logic: feed it altitude above the corridor (h) and horizontal distance to
 * the centreline (d) every frame; it returns splat opacity, Google-tiles clip
 * state and the active state. Every threshold has a hysteresis band so hovering
 * at a boundary doesn't flicker.
 */

export type ViewerState = "MACRO_ORBIT" | "APPROACH_BLEND" | "STREET_RAIL" | "STREET_FREE_ROAM";

export interface TransitionConfig {
  fadeStartAltitudeM: number;       // 120
  fadeEndAltitudeM: number;         // 35
  clipActivateAltitudeM: number;    // 45
  exitStreetAltitudeM: number;      // 50: leaving street mode by zooming out
  hysteresisM: number;              // 5
  corridorActivationRadiusM: number; // 150
}

export const DEFAULT_TRANSITION_CONFIG: TransitionConfig = {
  fadeStartAltitudeM: 120,
  fadeEndAltitudeM: 35,
  clipActivateAltitudeM: 45,
  exitStreetAltitudeM: 50,
  hysteresisM: 5,
  corridorActivationRadiusM: 150,
};

export interface TransitionOutputs {
  state: ViewerState;
  splatOpacity: number;
  splatVisible: boolean;
  googleTilesClipEnabled: boolean;
  /** true on the frame the state changed */
  changed: boolean;
}

const smoothstep = (x: number) => x * x * (3 - 2 * x);

export class TransitionController {
  private state: ViewerState = "MACRO_ORBIT";
  private clipEnabled = false;
  private freeRoam = false;
  /** Set by exitStreet(): no auto-entry until the camera has climbed above the exit altitude. */
  private exitLatch = false;

  constructor(private readonly cfg: TransitionConfig = DEFAULT_TRANSITION_CONFIG) {}

  get current(): ViewerState {
    return this.state;
  }

  get inStreet(): boolean {
    return this.state === "STREET_RAIL" || this.state === "STREET_FREE_ROAM";
  }

  setFreeRoam(enabled: boolean): void {
    this.freeRoam = enabled;
    if (this.inStreet) this.state = enabled ? "STREET_FREE_ROAM" : "STREET_RAIL";
  }

  /** Programmatic entry (click-to-fly finished). */
  enterStreet(): void {
    this.state = this.freeRoam ? "STREET_FREE_ROAM" : "STREET_RAIL";
    this.clipEnabled = true;
  }

  /** Programmatic exit (Esc / button); caller flies the camera up. */
  exitStreet(): void {
    this.state = "APPROACH_BLEND";
    this.exitLatch = true;
    this.freeRoam = false;
  }

  update(h: number, d: number): TransitionOutputs {
    const c = this.cfg;
    const half = c.hysteresisM * 0.5;
    const prev = this.state;

    const radius = c.corridorActivationRadiusM + (prev === "MACRO_ORBIT" ? -half : half);
    if (d > radius) {
      this.state = "MACRO_ORBIT";
      this.clipEnabled = false;
      return { state: this.state, splatOpacity: 0, splatVisible: false, googleTilesClipEnabled: false, changed: prev !== this.state };
    }

    if (this.exitLatch && h > c.exitStreetAltitudeM + half) this.exitLatch = false;
    if (this.inStreet) {
      if (h > c.exitStreetAltitudeM + half) this.state = "APPROACH_BLEND";
    } else {
      const enterBlend = c.fadeStartAltitudeM + (prev === "MACRO_ORBIT" ? -half : half);
      const enterStreet = c.fadeEndAltitudeM - half;
      if (h <= enterStreet && !this.exitLatch) this.state = this.freeRoam ? "STREET_FREE_ROAM" : "STREET_RAIL";
      else if (h <= enterBlend || this.exitLatch) this.state = "APPROACH_BLEND";
      else this.state = "MACRO_ORBIT";
    }

    if (!this.clipEnabled && h <= c.clipActivateAltitudeM - half) this.clipEnabled = true;
    else if (this.clipEnabled && h >= c.clipActivateAltitudeM + half && !this.inStreet) this.clipEnabled = false;
    if (this.inStreet) this.clipEnabled = true;

    const t = (c.fadeStartAltitudeM - h) / Math.max(1e-3, c.fadeStartAltitudeM - c.fadeEndAltitudeM);
    const splatOpacity = this.inStreet ? 1 : smoothstep(Math.min(1, Math.max(0, t)));

    return {
      state: this.state,
      splatOpacity,
      splatVisible: splatOpacity > 0.01,
      googleTilesClipEnabled: this.clipEnabled,
      changed: prev !== this.state,
    };
  }
}
