/**
 * Dependency-free WGS84/ENU math and the calibrated corridor transform.
 * Matrices are 4x4 column-major number arrays (same layout as Cesium.Matrix4.fromArray).
 */
import type { CalibrationOffset, Vec3 } from "./manifest";

const A = 6378137.0;
const F = 1 / 298.257223563;
const E2 = F * (2 - F);
const DEG = Math.PI / 180;

export type Mat4 = number[];

export function geodeticToEcef(latDeg: number, lonDeg: number, alt: number): Vec3 {
  const lat = latDeg * DEG, lon = lonDeg * DEG;
  const n = A / Math.sqrt(1 - E2 * Math.sin(lat) ** 2);
  return [
    (n + alt) * Math.cos(lat) * Math.cos(lon),
    (n + alt) * Math.cos(lat) * Math.sin(lon),
    (n * (1 - E2) + alt) * Math.sin(lat),
  ];
}

export function ecefToGeodetic([x, y, z]: Vec3): Vec3 {
  const lon = Math.atan2(y, x);
  const p = Math.hypot(x, y);
  let lat = Math.atan2(z, p * (1 - E2));
  let alt = 0;
  for (let i = 0; i < 6; i++) {
    const n = A / Math.sqrt(1 - E2 * Math.sin(lat) ** 2);
    alt = p / Math.cos(lat) - n;
    lat = Math.atan2(z, p * (1 - (E2 * n) / (n + alt)));
  }
  return [lat / DEG, lon / DEG, alt];
}

/** Column-major ENU -> ECEF at the anchor. */
export function enuToEcef(latDeg: number, lonDeg: number, alt: number): Mat4 {
  const lat = latDeg * DEG, lon = lonDeg * DEG;
  const sl = Math.sin(lat), cl = Math.cos(lat), so = Math.sin(lon), co = Math.cos(lon);
  const [ox, oy, oz] = geodeticToEcef(latDeg, lonDeg, alt);
  return [-so, co, 0, 0, -sl * co, -sl * so, cl, 0, cl * co, cl * so, sl, 0, ox, oy, oz, 1];
}

export function mul(a: Mat4, b: Mat4): Mat4 {
  const r = new Array(16).fill(0);
  for (let c = 0; c < 4; c++)
    for (let row = 0; row < 4; row++)
      for (let k = 0; k < 4; k++) r[c * 4 + row] += a[k * 4 + row] * b[c * 4 + k];
  return r;
}

/** Inverse of a rigid/similarity transform (uniform scale). */
export function invertAffine(m: Mat4): Mat4 {
  const s2 = m[0] ** 2 + m[1] ** 2 + m[2] ** 2;
  const r = [m[0], m[4], m[8], 0, m[1], m[5], m[9], 0, m[2], m[6], m[10], 0, 0, 0, 0, 1].map((v, i) =>
    i % 4 === 3 || i >= 12 ? v : v / s2,
  );
  const t = [m[12], m[13], m[14]];
  for (let row = 0; row < 3; row++) r[12 + row] = -(r[row] * t[0] + r[4 + row] * t[1] + r[8 + row] * t[2]);
  return r;
}

export function transformPoint(m: Mat4, [x, y, z]: Vec3): Vec3 {
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12],
    m[1] * x + m[5] * y + m[9] * z + m[13],
    m[2] * x + m[6] * y + m[10] * z + m[14],
  ];
}

export function transformVector(m: Mat4, [x, y, z]: Vec3): Vec3 {
  return [m[0] * x + m[4] * y + m[8] * z, m[1] * x + m[5] * y + m[9] * z, m[2] * x + m[6] * y + m[10] * z];
}

/**
 * Calibration in the corridor ENU frame, pivoting at the anchor:
 * p' = T(e, n, u) * Rz(-heading) * Rx(pitch) * Ry(roll) * scale * p.
 * Heading is clockwise from north (compass), pitch raises the far (north) end,
 * roll tilts east side up.
 */
export function calibrationMatrix(c: CalibrationOffset): Mat4 {
  const h = -c.heading_deg * DEG, p = c.pitch_deg * DEG, r = -c.roll_deg * DEG;
  const rz: Mat4 = [Math.cos(h), Math.sin(h), 0, 0, -Math.sin(h), Math.cos(h), 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const rx: Mat4 = [1, 0, 0, 0, 0, Math.cos(p), Math.sin(p), 0, 0, -Math.sin(p), Math.cos(p), 0, 0, 0, 0, 1];
  const ry: Mat4 = [Math.cos(r), 0, -Math.sin(r), 0, 0, 1, 0, 0, Math.sin(r), 0, Math.cos(r), 0, 0, 0, 0, 1];
  const s = c.scale;
  const sc: Mat4 = [s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, 0, 0, 0, 1];
  const t: Mat4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, c.east_m, c.north_m, c.up_m, 1];
  return mul(t, mul(rz, mul(rx, mul(ry, sc))));
}

/** Corridor frames: local (calibrated ENU) -> world, and the anchor-only frame. */
export interface CorridorFrame {
  anchor: Mat4;        // uncalibrated ENU -> ECEF (tileset root.transform)
  local: Mat4;         // anchor * calibration: corridor ENU -> ECEF
  worldFromLocal: Mat4;
  localFromWorld: Mat4;
  tilesetModelMatrix: Mat4; // anchor * C * anchor^-1, layered on top of root.transform
}

export function corridorFrame(anchor: { lat: number; lon: number; alt_m: number }, c: CalibrationOffset): CorridorFrame {
  const a = enuToEcef(anchor.lat, anchor.lon, anchor.alt_m);
  const local = mul(a, calibrationMatrix(c));
  return {
    anchor: a,
    local,
    worldFromLocal: local,
    localFromWorld: invertAffine(local),
    tilesetModelMatrix: mul(local, invertAffine(a)),
  };
}

/** ENU direction for a compass heading (deg, clockwise from north) and pitch (deg, + up). */
export function directionFromHeadingPitch(headingDeg: number, pitchDeg: number): Vec3 {
  const h = headingDeg * DEG, p = pitchDeg * DEG;
  return [Math.sin(h) * Math.cos(p), Math.cos(h) * Math.cos(p), Math.sin(p)];
}

export function headingOf([e, n]: Vec3 | [number, number]): number {
  return Math.atan2(e, n) / DEG;
}
