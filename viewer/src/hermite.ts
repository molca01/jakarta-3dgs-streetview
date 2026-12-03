/** Cubic Hermite fly-in path (positions in any Cartesian frame) with ease-in-out timing. */
import type { Vec3 } from "./manifest";

export interface FlyPath {
  duration: number;
  sample(t: number): { pos: Vec3; blend: number };
}

/**
 * Curve from `start` to `end` that drops steeply onto the street: the start
 * tangent points along the straight line, the end tangent arrives level along
 * `endForward`, so the camera ends up looking down the road.
 */
export function hermiteFlyPath(start: Vec3, end: Vec3, endForward: Vec3, duration = 3.0): FlyPath {
  const chord = Math.hypot(end[0] - start[0], end[1] - start[1], end[2] - start[2]);
  const m0: Vec3 = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
  const m1: Vec3 = [endForward[0] * chord * 0.6, endForward[1] * chord * 0.6, endForward[2] * chord * 0.6];
  return {
    duration,
    sample(t: number) {
      const u = Math.min(1, Math.max(0, t / duration));
      const e = u < 0.5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2; // easeInOutCubic
      const e2 = e * e, e3 = e2 * e;
      const h00 = 2 * e3 - 3 * e2 + 1, h10 = e3 - 2 * e2 + e, h01 = -2 * e3 + 3 * e2, h11 = e3 - e2;
      const pos = [0, 1, 2].map((k) => h00 * start[k] + h10 * m0[k] + h01 * end[k] + h11 * m1[k]) as Vec3;
      return { pos, blend: e };
    },
  };
}
