/**
 * Drive mode: a car on the reconstructed road with a racing-game chase camera.
 *
 * Physics is a kinematic bicycle model (no tyre slip) in the corridor's local ENU
 * frame: W/S throttle and brake/reverse, A/D steer, Space handbrake. The car stays inside
 * the strip we actually reconstructed: past `lateralLimit` from the drive path it
 * scrapes along an invisible wall and loses speed. Splats are not solid, so
 * there are no other collisions.
 */
import * as Cesium from "cesium";
import type { Corridor } from "./corridor";
import { mul, transformVector, type Mat4 } from "./enu";
import type { Vec3 } from "./manifest";
import type { Trajectory } from "./trajectory";

export const CAR = {
  wheelbase: 2.6,
  maxForward: 25,   // m/s (90 km/h)
  maxReverse: 5,
  accel: 4.0,
  brake: 9.0,
  handbrake: 14.0,
  rolling: 0.35,    // m/s^2
  drag: 0.0025,     // * v^2
  maxSteerDeg: 32,
  steerRateDeg: 140,
};

export interface CarInput {
  throttle: boolean;
  reverse: boolean;   // brake while rolling forward, then reverse
  left: boolean;
  right: boolean;
  handbrake: boolean;
}

export interface CarState {
  pos: Vec3;        // road level, corridor frame
  heading: number;  // compass deg (0 = north, clockwise)
  speed: number;    // m/s, negative = reversing
  steer: number;    // deg, + = left
  scraping: boolean;
}

export function newCar(traj: Trajectory, s: number): CarState {
  const p = traj.position(s);
  const f = traj.forward(s);
  return { pos: [p[0], p[1], p[2]], heading: compass(f), speed: 0, steer: 0, scraping: false };
}

export function compass([e, n]: Vec3 | [number, number]): number {
  return ((Math.atan2(e, n) * 180) / Math.PI + 360) % 360;
}

const approach = (v: number, target: number, rate: number) =>
  v < target ? Math.min(target, v + rate) : Math.max(target, v - rate);

/** Advance the car by dt seconds (mutates and returns st). */
export function stepCar(st: CarState, inp: CarInput, dt: number, traj: Trajectory, lateralLimit: number): CarState {
  // longitudinal
  let a = 0;
  if (inp.throttle) a += st.speed < -0.2 ? CAR.brake : CAR.accel;
  if (inp.reverse) a -= st.speed > 0.2 ? CAR.brake : CAR.accel;
  let v = st.speed + a * dt;
  const resist = (CAR.rolling + CAR.drag * v * v + (inp.handbrake ? CAR.handbrake : 0)) * dt;
  if (!inp.throttle && !inp.reverse || inp.handbrake) v = Math.sign(v) * Math.max(0, Math.abs(v) - resist);
  else v -= Math.sign(v) * CAR.drag * v * v * dt;
  v = Math.max(-CAR.maxReverse, Math.min(CAR.maxForward, v));

  // steering: less lock at speed, so it stays controllable at 90 km/h
  const lock = CAR.maxSteerDeg / (1 + Math.abs(v) / 9);
  const target = ((inp.left ? 1 : 0) - (inp.right ? 1 : 0)) * lock;
  st.steer = approach(st.steer, target, CAR.steerRateDeg * dt);
  const yawRate = (v / CAR.wheelbase) * Math.tan((st.steer * Math.PI) / 180); // rad/s, + = left (CCW)
  st.heading = (st.heading - (yawRate * 180) / Math.PI * dt + 360) % 360;

  const h = (st.heading * Math.PI) / 180;
  let next: Vec3 = [st.pos[0] + Math.sin(h) * v * dt, st.pos[1] + Math.cos(h) * v * dt, st.pos[2]];

  // stay on the reconstructed strip, and stop at the ends of the drive path
  const pr = traj.project(next);
  st.scraping = false;
  const f = traj.forward(pr.s);
  const left: Vec3 = [-f[1], f[0], 0];
  if (Math.abs(pr.lateral) > lateralLimit) {
    const lat = Math.sign(pr.lateral) * lateralLimit;
    next = [pr.closest[0] + left[0] * lat, pr.closest[1] + left[1] * lat, next[2]];
    v *= Math.max(0, 1 - 1.2 * dt);
    st.scraping = true;
    // glance off the wall: swing the nose toward the road direction (whichever way we're going)
    const along0 = Math.sin(h) * f[0] + Math.cos(h) * f[1];
    const roadHeading = compass(along0 >= 0 ? f : [-f[0], -f[1], 0]);
    const diff = ((roadHeading - st.heading + 540) % 360) - 180;
    st.heading = (st.heading + Math.sign(diff) * Math.min(Math.abs(diff), 120 * dt) + 360) % 360;
  }
  const along = Math.sin(h) * f[0] + Math.cos(h) * f[1]; // heading . path tangent
  if ((pr.s <= 0.01 && v * along < 0) || (pr.s >= traj.length - 0.01 && v * along > 0)) {
    v = 0;
    next = [st.pos[0], st.pos[1], st.pos[2]];
  }
  next[2] = traj.position(traj.project(next).s)[2];
  st.pos = next;
  st.speed = v;
  return st;
}

/** Column-major local transform: translate to pos, yaw so that model +X points along the compass heading. */
export function carLocalMatrix(st: CarState): Mat4 {
  const th = ((90 - st.heading) * Math.PI) / 180;
  const c = Math.cos(th), s = Math.sin(th);
  return [c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, st.pos[0], st.pos[1], st.pos[2], 1];
}

const CHASE_BACK = 6.5;
const CHASE_UP = 2.4;
const LOOK_AHEAD = 4;
const LOOK_UP = 1.0;

/** Cesium side: the car model plus the chase camera. */
export class CarRig {
  state?: CarState;
  orbitDeg = 0;   // drag to swing the camera around the car
  private model?: Cesium.Model;
  private loading?: Promise<void>;
  private cam?: Vec3; // smoothed camera position (local)

  constructor(private readonly viewer: Cesium.Viewer, private readonly url = `${import.meta.env.BASE_URL}models/car.glb`) {}

  private async ensureModel(): Promise<void> {
    if (this.model || this.loading) return this.loading;
    // Cesium assumes glTF models face +Z; ours faces +X
    this.loading = Cesium.Model.fromGltfAsync({ url: this.url, show: false, forwardAxis: Cesium.Axis.X }).then((m) => {
      this.model = this.viewer.scene.primitives.add(m);
    });
    return this.loading;
  }

  start(corridor: Corridor, s: number): void {
    this.state = newCar(corridor.trajectory, s);
    this.cam = undefined;
    this.orbitDeg = 0;
    void this.ensureModel();
  }

  stop(): void {
    this.state = undefined;
    if (this.model) this.model.show = false;
  }

  get speedKmh(): number {
    return Math.abs(this.state?.speed ?? 0) * 3.6;
  }

  tick(corridor: Corridor, inp: CarInput, dt: number): void {
    const st = this.state;
    if (!st) return;
    stepCar(st, inp, dt, corridor.trajectory, Math.max(4, corridor.transition.free_roam_lateral_limit_m));
    const world = corridor.frame.worldFromLocal;
    if (this.model) {
      this.model.modelMatrix = Cesium.Matrix4.fromArray(mul(world, carLocalMatrix(st)));
      this.model.show = true;
    }
    // chase camera: behind the car (plus orbit offset), smoothed so turns feel weighty
    const h = ((st.heading + this.orbitDeg) * Math.PI) / 180;
    const back: Vec3 = [-Math.sin(h), -Math.cos(h), 0];
    const target: Vec3 = [st.pos[0] + back[0] * CHASE_BACK, st.pos[1] + back[1] * CHASE_BACK, st.pos[2] + CHASE_UP];
    const k = this.cam ? 1 - Math.exp(-dt * 5) : 1;
    this.cam = this.cam
      ? [this.cam[0] + (target[0] - this.cam[0]) * k, this.cam[1] + (target[1] - this.cam[1]) * k,
         this.cam[2] + (target[2] - this.cam[2]) * k]
      : target;
    const hh = (st.heading * Math.PI) / 180;
    const look: Vec3 = [st.pos[0] + Math.sin(hh) * LOOK_AHEAD, st.pos[1] + Math.cos(hh) * LOOK_AHEAD, st.pos[2] + LOOK_UP];
    const dir: Vec3 = [look[0] - this.cam[0], look[1] - this.cam[1], look[2] - this.cam[2]];
    const n = Math.hypot(...dir);
    const d: Vec3 = [dir[0] / n, dir[1] / n, dir[2] / n];
    const right: Vec3 = [d[1], -d[0], 0];
    const up: Vec3 = [right[1] * d[2] - right[2] * d[1], right[2] * d[0] - right[0] * d[2], right[0] * d[1] - right[1] * d[0]];
    const norm = (v: Vec3) => Cesium.Cartesian3.normalize(new Cesium.Cartesian3(...v), new Cesium.Cartesian3());
    this.viewer.camera.setView({
      destination: corridor.toWorld(this.cam),
      orientation: { direction: norm(transformVector(world, d)), up: norm(transformVector(world, up)) },
    });
  }
}
