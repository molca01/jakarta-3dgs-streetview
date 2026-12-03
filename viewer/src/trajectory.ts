/** Arc-length parameterised driving path (Catmull-Rom through the manifest waypoints). */
import type { TrajectoryPoint, Vec3 } from "./manifest";

export interface Projection {
  s: number;          // arc length of the closest point
  lateral: number;    // signed horizontal offset, + = left of travel direction
  distance: number;   // horizontal distance to the path
  closest: Vec3;
}

export class Trajectory {
  readonly points: TrajectoryPoint[];
  readonly length: number;

  constructor(points: TrajectoryPoint[]) {
    if (points.length < 2) throw new Error("trajectory needs at least 2 points");
    this.points = points;
    this.length = points[points.length - 1].s_m;
  }

  private segment(s: number): [number, number] {
    const p = this.points;
    let lo = 0, hi = p.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (p[mid].s_m <= s) lo = mid; else hi = mid;
    }
    const span = p[hi].s_m - p[lo].s_m;
    return [lo, span > 0 ? (s - p[lo].s_m) / span : 0];
  }

  /** Position on the centripetal-free uniform Catmull-Rom spline at arc length s (clamped). */
  position(s: number): Vec3 {
    const p = this.points;
    const [i, t] = this.segment(Math.min(Math.max(s, 0), this.length));
    const p0 = p[Math.max(i - 1, 0)].pos, p1 = p[i].pos;
    const p2 = p[Math.min(i + 1, p.length - 1)].pos, p3 = p[Math.min(i + 2, p.length - 1)].pos;
    const t2 = t * t, t3 = t2 * t;
    return [0, 1, 2].map((k) =>
      0.5 * (2 * p1[k] + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 +
        (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3),
    ) as Vec3;
  }

  /** Unit horizontal travel direction at s. */
  forward(s: number): Vec3 {
    const d = 0.5;
    const a = this.position(s - d), b = this.position(s + d);
    const e = b[0] - a[0], n = b[1] - a[1];
    const len = Math.hypot(e, n) || 1;
    return [e / len, n / len, 0];
  }

  /** Closest point on the polyline (horizontal plane). */
  project(q: Vec3): Projection {
    const p = this.points;
    let best: Projection = { s: 0, lateral: 0, distance: Infinity, closest: p[0].pos };
    for (let i = 0; i < p.length - 1; i++) {
      const a = p[i].pos, b = p[i + 1].pos;
      const de = b[0] - a[0], dn = b[1] - a[1];
      const l2 = de * de + dn * dn;
      const t = l2 > 0 ? Math.min(1, Math.max(0, ((q[0] - a[0]) * de + (q[1] - a[1]) * dn) / l2)) : 0;
      const ce = a[0] + t * de, cn = a[1] + t * dn;
      const dist = Math.hypot(q[0] - ce, q[1] - cn);
      if (dist < best.distance) {
        const len = Math.sqrt(l2) || 1;
        const lateral = (de * (q[1] - a[1]) - dn * (q[0] - a[0])) / len;
        best = {
          s: p[i].s_m + t * (p[i + 1].s_m - p[i].s_m),
          lateral,
          distance: dist,
          closest: [ce, cn, a[2] + t * (b[2] - a[2])],
        };
      }
    }
    return best;
  }

  /** Clamp a free-roam position to +-lateralLimit of the path and [minUp, maxUp] above it. */
  clamp(q: Vec3, lateralLimit: number, minUp: number, maxUp: number): Vec3 {
    const pr = this.project(q);
    let [e, n] = [q[0], q[1]];
    if (pr.distance > lateralLimit) {
      const k = lateralLimit / pr.distance;
      e = pr.closest[0] + (q[0] - pr.closest[0]) * k;
      n = pr.closest[1] + (q[1] - pr.closest[1]) * k;
    }
    const ground = pr.closest[2];
    const u = Math.min(Math.max(q[2], ground + minUp), ground + maxUp);
    return [e, n, u];
  }
}

/** Closed polygon (EN, counter-clockwise) buffering the path by halfWidth with round caps. */
export function bufferPath(traj: Trajectory, halfWidth: number, step = 2, capSegments = 6): [number, number][] {
  const n = Math.max(2, Math.ceil(traj.length / step) + 1);
  const left: [number, number][] = [], right: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const s = (traj.length * i) / (n - 1);
    const p = traj.position(s), f = traj.forward(s);
    left.push([p[0] - f[1] * halfWidth, p[1] + f[0] * halfWidth]);
    right.push([p[0] + f[1] * halfWidth, p[1] - f[0] * halfWidth]);
  }
  // End cap sweeps CCW from the right normal through "forward"; the start cap
  // (sign = -1) sweeps from the left normal through "backward".
  const cap = (s: number, sign: number) => {
    const p = traj.position(s), f = traj.forward(s);
    const a0 = Math.atan2(-f[0] * sign, f[1] * sign);
    const out: [number, number][] = [];
    for (let k = 1; k <= capSegments; k++) {
      const a = a0 + (Math.PI * k) / (capSegments + 1);
      out.push([p[0] + halfWidth * Math.cos(a), p[1] + halfWidth * Math.sin(a)]);
    }
    return out;
  };
  const ring = [...right, ...cap(traj.length, 1), ...left.reverse(), ...cap(0, -1)];
  ring.push(ring[0]);
  return ring;
}
