/**
 * Street-level camera: Rail Drive (W/S or arrows along the spline, drag to look
 * around 360 deg) and Free Roam (WASD + R/F, clamped to the corridor).
 */
import * as Cesium from "cesium";
import { CarRig } from "./car";
import type { Corridor } from "./corridor";
import { directionFromHeadingPitch, headingOf, transformVector } from "./enu";
import type { Vec3 } from "./manifest";

const RAIL_SPEED = 8;     // m/s
const ROAM_SPEED = 3;
const FAST = 3;
const LOOK_DEG_PER_PX = 0.18;
const ROAM_MIN_UP = 1.0;
const ROAM_MAX_UP = 8.0;

export type StreetMode = "rail" | "free" | "drive";

export class StreetNavigator {
  active = false;
  mode: StreetMode = "rail";
  s = 0;
  yawOffset = 0;   // look direction relative to travel heading (deg)
  pitch = -3;
  clampRegularLook = false;
  private roamPos: Vec3 = [0, 0, 0];
  private roamHeading = 0;
  private keys = new Set<string>();
  private dragging: { x: number; y: number } | null = null;
  private corridor?: Corridor;
  readonly car: CarRig;

  constructor(private readonly viewer: Cesium.Viewer) {
    this.car = new CarRig(viewer);
    window.addEventListener("keydown", (e) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      this.keys.add(e.key.toLowerCase());
    });
    window.addEventListener("keyup", (e) => this.keys.delete(e.key.toLowerCase()));
    window.addEventListener("blur", () => this.keys.clear());
    const canvas = viewer.scene.canvas;
    canvas.addEventListener("pointerdown", (e) => {
      if (this.active) this.dragging = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener("pointerup", () => (this.dragging = null));
    window.addEventListener("pointermove", (e) => {
      if (!this.active || !this.dragging) return;
      const dx = e.clientX - this.dragging.x, dy = e.clientY - this.dragging.y;
      this.dragging = { x: e.clientX, y: e.clientY };
      this.look(-dx * LOOK_DEG_PER_PX, dy * LOOK_DEG_PER_PX);
    });
  }

  private look(dYaw: number, dPitch: number): void {
    if (this.mode === "drive") {
      this.car.orbitDeg = Math.max(-180, Math.min(180, this.car.orbitDeg - dYaw));
      return;
    }
    if (this.mode === "rail") {
      this.yawOffset = ((this.yawOffset - dYaw + 540) % 360) - 180;
      if (this.clampRegularLook && this.corridor?.manifest.camera_type === "regular") {
        this.yawOffset = Math.max(-100, Math.min(100, this.yawOffset));
      }
    } else {
      this.roamHeading = (this.roamHeading - dYaw + 360) % 360;
    }
    this.pitch = Math.max(-80, Math.min(80, this.pitch + dPitch));
  }

  /** Looking further than this off the travel axis in a regular (forward-only) capture shows voids. */
  get offAxisWarning(): boolean {
    return this.active && this.mode === "rail" && this.corridor?.manifest.camera_type === "regular" &&
      Math.abs(this.yawOffset) > 100;
  }

  attach(corridor: Corridor, s: number): void {
    this.corridor = corridor;
    this.s = Math.max(0, Math.min(corridor.trajectory.length, s));
    this.yawOffset = 0;
    this.pitch = -3;
    this.active = true;
    const p = corridor.trajectory.position(this.s);
    this.roamPos = [p[0], p[1], p[2] + corridor.transition.street_eye_height_m];
    this.roamHeading = headingOf(corridor.trajectory.forward(this.s));
    this.viewer.scene.screenSpaceCameraController.enableInputs = false;
    this.apply();
  }

  detach(): void {
    this.car.stop();
    this.mode = "rail";
    this.active = false;
    this.dragging = null;
    this.viewer.scene.screenSpaceCameraController.enableInputs = true;
  }

  setMode(mode: StreetMode): void {
    if (!this.corridor || mode === this.mode) return;
    // leaving drive: continue from where the car is
    const carPos = this.mode === "drive" && this.car.state ? this.car.state.pos : null;
    if (carPos) {
      this.s = this.corridor.trajectory.project(carPos).s;
      this.roamPos = [carPos[0], carPos[1], carPos[2] + this.corridor.transition.street_eye_height_m];
      this.roamHeading = this.car.state!.heading;
      this.car.stop();
    }
    if (mode === "drive") {
      const s = this.mode === "free" ? this.corridor.trajectory.project(this.roamPos).s : this.s;
      this.car.start(this.corridor, s);
    } else if (carPos) {
      this.yawOffset = 0;
    } else if (mode === "free") {
      const p = this.corridor.trajectory.position(this.s);
      this.roamPos = [p[0], p[1], p[2] + this.corridor.transition.street_eye_height_m];
      this.roamHeading = (headingOf(this.corridor.trajectory.forward(this.s)) + this.yawOffset + 360) % 360;
    } else {
      this.s = this.corridor.trajectory.project(this.roamPos).s;
      this.yawOffset = 0;
    }
    this.mode = mode;
  }

  /** Current eye position in the corridor frame. */
  eyeLocal(): Vec3 {
    if (!this.corridor) return [0, 0, 0];
    if (this.mode === "free") return this.roamPos;
    if (this.mode === "drive" && this.car.state) {
      const c = this.car.state.pos;
      return [c[0], c[1], c[2] + this.corridor.transition.street_eye_height_m];
    }
    const p = this.corridor.trajectory.position(this.s);
    return [p[0], p[1], p[2] + this.corridor.transition.street_eye_height_m];
  }

  /** Current view heading (deg, compass) in the corridor frame. */
  headingLocal(): number {
    if (!this.corridor) return 0;
    if (this.mode === "free") return this.roamHeading;
    if (this.mode === "drive" && this.car.state) return this.car.state.heading;
    return headingOf(this.corridor.trajectory.forward(this.s)) + this.yawOffset;
  }

  tick(dt: number): void {
    if (!this.active || !this.corridor) return;
    const k = this.keys;
    const fast = k.has("shift") ? FAST : 1;
    if (this.mode === "drive") {
      this.car.tick(this.corridor, {
        throttle: k.has("w") || k.has("arrowup"), reverse: k.has("s") || k.has("arrowdown"),
        left: k.has("a") || k.has("arrowleft"), right: k.has("d") || k.has("arrowright"), handbrake: k.has(" "),
      }, dt);
      return; // the rig places the camera
    }
    if (this.mode === "rail") {
      const dir = (k.has("w") || k.has("arrowup") ? 1 : 0) - (k.has("s") || k.has("arrowdown") ? 1 : 0);
      this.s = Math.max(0, Math.min(this.corridor.trajectory.length, this.s + dir * RAIL_SPEED * fast * dt));
      const turn = (k.has("arrowleft") ? 1 : 0) - (k.has("arrowright") ? 1 : 0);
      if (turn) this.look(turn * 90 * dt, 0);
    } else {
      const fwd = (k.has("w") ? 1 : 0) - (k.has("s") ? 1 : 0);
      const side = (k.has("d") ? 1 : 0) - (k.has("a") ? 1 : 0);
      const up = (k.has("r") ? 1 : 0) - (k.has("f") ? 1 : 0);
      const turn = (k.has("arrowleft") ? 1 : 0) - (k.has("arrowright") ? 1 : 0);
      if (turn) this.look(turn * 90 * dt, 0);
      const h = (this.roamHeading * Math.PI) / 180;
      const v = ROAM_SPEED * fast * dt;
      const next: Vec3 = [
        this.roamPos[0] + (Math.sin(h) * fwd + Math.cos(h) * side) * v,
        this.roamPos[1] + (Math.cos(h) * fwd - Math.sin(h) * side) * v,
        this.roamPos[2] + up * v,
      ];
      this.roamPos = this.corridor.trajectory.clamp(
        next, this.corridor.transition.free_roam_lateral_limit_m, ROAM_MIN_UP, ROAM_MAX_UP);
    }
    this.apply();
  }

  /** Place the Cesium camera at the eye with the current heading/pitch. */
  apply(): void {
    if (!this.corridor) return;
    const local = this.corridor.frame.worldFromLocal;
    const dirL = directionFromHeadingPitch(this.headingLocal(), this.pitch);
    const rightL: Vec3 = [dirL[1], -dirL[0], 0];
    const upL: Vec3 = [
      rightL[1] * dirL[2] - rightL[2] * dirL[1],
      rightL[2] * dirL[0] - rightL[0] * dirL[2],
      rightL[0] * dirL[1] - rightL[1] * dirL[0],
    ];
    const norm = (v: Vec3) => Cesium.Cartesian3.normalize(new Cesium.Cartesian3(...v), new Cesium.Cartesian3());
    this.viewer.camera.setView({
      destination: this.corridor.toWorld(this.eyeLocal()),
      orientation: { direction: norm(transformVector(local, dirL)), up: norm(transformVector(local, upL)) },
    });
  }
}
