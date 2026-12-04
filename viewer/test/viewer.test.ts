import { describe, expect, it } from "vitest";
import {
  calibrationMatrix, corridorFrame, directionFromHeadingPitch, ecefToGeodetic, enuToEcef, invertAffine, mul,
  transformPoint,
} from "../src/enu";
import { hermiteFlyPath } from "../src/hermite";
import { DEFAULT_CALIBRATION, type TrajectoryPoint, type Vec3 } from "../src/manifest";
import { Trajectory, bufferPath } from "../src/trajectory";
import { TransitionController } from "../src/transition_controller";

const close = (a: number[], b: number[], tol = 1e-6) =>
  a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(tol));

describe("enu", () => {
  it("matches the Python pipeline's ENU->ECEF matrix", () => {
    // python -c "from pipeline.geo import enu_to_ecef_matrix; print(enu_to_ecef_matrix(-6.195, 106.82302, 12).T.ravel())"
    const ref = [-0.957203, -0.289416, 0, 0, -0.031232, 0.103294, 0.99416, 0, -0.287726, 0.951614, -0.107913, 0,
      -1835232.876438, 6069769.898714, -683701.670301, 1];
    close(enuToEcef(-6.195, 106.82302, 12), ref, 1e-5);
  });

  it("round-trips local points through the calibrated frame", () => {
    const f = corridorFrame({ lat: -6.195, lon: 106.823, alt_m: 10 },
      { ...DEFAULT_CALIBRATION, east_m: 3, north_m: -2, up_m: 1, heading_deg: 7, pitch_deg: 1, roll_deg: -2, scale: 1.02 });
    const p: Vec3 = [12, 80, 1.5];
    close(transformPoint(f.localFromWorld, transformPoint(f.worldFromLocal, p)), p, 1e-6);
    close(mul(f.tilesetModelMatrix, f.anchor), f.local, 1e-3);
  });

  it("calibration: translation is in metres, heading is clockwise", () => {
    const c = calibrationMatrix({ ...DEFAULT_CALIBRATION, east_m: 5, heading_deg: 90 });
    close(transformPoint(c, [0, 10, 0]), [15, 0, 0]); // north rotated to east, then +5 east
    const g = ecefToGeodetic(transformPoint(enuToEcef(-6.2, 106.8, 0), [0, 0, 20]));
    close([g[0], g[1], g[2]], [-6.2, 106.8, 20], 1e-6);
    close(invertAffine(mul(c, invertAffine(c))), [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 1e-9);
  });

  it("heading/pitch direction", () => {
    close(directionFromHeadingPitch(0, 0), [0, 1, 0]);
    close(directionFromHeadingPitch(90, 0), [1, 0, 0]);
    close(directionFromHeadingPitch(0, 90), [0, 0, 1]);
  });
});

function straight(len: number): TrajectoryPoint[] {
  return Array.from({ length: len + 1 }, (_, i) => ({ s_m: i, pos: [0, i, 0] as Vec3, forward: [0, 1, 0] as Vec3 }));
}

describe("trajectory", () => {
  const t = new Trajectory(straight(100));

  it("samples and projects along the path", () => {
    close(t.position(42.5), [0, 42.5, 0]);
    close(t.forward(10), [0, 1, 0]);
    const pr = t.project([-3, 20, 5]);
    expect(pr.s).toBeCloseTo(20);
    expect(pr.lateral).toBeCloseTo(3); // west of a northbound path = left
    expect(pr.distance).toBeCloseTo(3);
  });

  it("clamps free roam laterally and vertically", () => {
    close(t.clamp([20, 50, 30], 8, 1, 8), [8, 50, 8]);
    close(t.clamp([2, 50, 0], 8, 1, 8), [2, 50, 1]);
  });

  it("buffers into a closed CCW ring of the right area", () => {
    const ring = bufferPath(t, 10);
    expect(ring[0]).toEqual(ring[ring.length - 1]);
    let area = 0;
    for (let i = 0; i < ring.length - 1; i++) area += ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1];
    area /= 2;
    expect(area).toBeGreaterThan(0);
    expect(area / (2 * 10 * 100 + Math.PI * 100)).toBeCloseTo(1, 1);
  });
});

describe("transition controller", () => {
  it("walks MACRO -> BLEND -> STREET with fade and clip", () => {
    const c = new TransitionController();
    expect(c.update(300, 10).state).toBe("MACRO_ORBIT");
    const mid = c.update(77.5, 10);
    expect(mid.state).toBe("APPROACH_BLEND");
    expect(mid.splatOpacity).toBeCloseTo(0.5, 2);
    expect(mid.googleTilesClipEnabled).toBe(false);
    expect(c.update(40, 10).googleTilesClipEnabled).toBe(true);
    const street = c.update(2, 10);
    expect(street.state).toBe("STREET_RAIL");
    expect(street.splatOpacity).toBe(1);
    c.setFreeRoam(true);
    expect(c.update(3, 4).state).toBe("STREET_FREE_ROAM");
  });

  it("does not flicker inside the hysteresis band", () => {
    const c = new TransitionController();
    c.update(130, 0);
    expect(c.update(119, 0).state).toBe("MACRO_ORBIT"); // needs to go below 117.5
    expect(c.update(117, 0).state).toBe("APPROACH_BLEND");
    expect(c.update(121, 0).state).toBe("APPROACH_BLEND"); // needs to go above 122.5
    expect(c.update(123, 0).state).toBe("MACRO_ORBIT");
    c.update(40, 0);
    expect(c.update(46, 0).googleTilesClipEnabled).toBe(true);
    expect(c.update(48, 0).googleTilesClipEnabled).toBe(false);
  });

  it("stays out of street mode after an explicit exit until the camera has climbed away", () => {
    const c = new TransitionController();
    c.enterStreet();
    expect(c.update(1.8, 0).state).toBe("STREET_RAIL");
    c.exitStreet();
    expect(c.update(1.8, 0).state).toBe("APPROACH_BLEND"); // fly-out starts at street level
    expect(c.update(30, 0).state).toBe("APPROACH_BLEND");
    expect(c.update(60, 0).state).toBe("APPROACH_BLEND"); // latch cleared above 52.5 m
    expect(c.update(20, 0).state).toBe("STREET_RAIL");    // manual zoom-in works again
  });

  it("is always MACRO far from the corridor and exits street above 50 m", () => {
    const c = new TransitionController();
    expect(c.update(10, 500).state).toBe("MACRO_ORBIT");
    c.enterStreet();
    expect(c.update(45, 0).state).toBe("STREET_RAIL");
    expect(c.update(53, 0).state).toBe("APPROACH_BLEND");
  });
});

describe("fly-in path", () => {
  it("starts and ends at the endpoints within 3.5 s", () => {
    const p = hermiteFlyPath([0, -300, 500], [0, 0, 1.8], [0, 1, 0], 3.0);
    expect(p.duration).toBeLessThan(3.5);
    close(p.sample(0).pos, [0, -300, 500]);
    close(p.sample(3).pos, [0, 0, 1.8]);
    expect(p.sample(1.5).blend).toBeCloseTo(0.5);
  });
});

describe("overlays", async () => {
  const { lonLatToLocal, roadWidthM, SimulatedSensorSource, mulberry32, ringNearPath } = await import("../src/overlays");
  const anchor = { lat: -6.2043, lon: 106.8225, alt_m: 0 };

  it("flags footprints near the drive path for hiding at street level", () => {
    const path: [number, number][] = [[0, 0], [0, 100]];
    const box = (x0: number, y0: number, s = 10): [number, number][] => [[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]];
    expect(ringNearPath(box(20, 40), path, 30)).toBe(true);   // facade 20 m from the road
    expect(ringNearPath(box(45, 40), path, 30)).toBe(false);  // one block back
    expect(ringNearPath(box(-5, 40), path, 30)).toBe(true);   // footprint straddles the road
    expect(ringNearPath(box(-500, -500, 2000), path, 30)).toBe(true); // path entirely inside a huge outline
  });

  it("lon/lat -> local ENU: 0.001 deg north is ~110.6 m north", () => {
    const p = lonLatToLocal(anchor, anchor.lon, anchor.lat + 0.001);
    expect(Math.abs(p[0])).toBeLessThan(0.01);
    expect(p[1]).toBeCloseTo(110.6, 0);
  });

  it("road width prefers the tagged width, else lanes x 3.3 m", () => {
    expect(roadWidthM({ kind: "road", lanes: 4 })).toBeCloseTo(13.2);
    expect(roadWidthM({ kind: "road", lanes: 2, width_m: 9 })).toBe(9);
  });

  it("simulated sensors are deterministic, flagged, and roadside", async () => {
    const pts: TrajectoryPoint[] = Array.from({ length: 201 }, (_, i) => ({ s_m: i, pos: [0, i, 0], forward: [0, 1, 0] }));
    const traj = new Trajectory(pts);
    const a = await new SimulatedSensorSource(traj, "x", () => 0).read();
    const b = await new SimulatedSensorSource(traj, "x", () => 0).read();
    expect(a).toEqual(b);
    expect(a.length).toBe(5);
    for (const r of a) {
      expect(r.simulated).toBe(true);
      const lateral = Math.abs(r.local![0]);
      expect(lateral).toBeGreaterThan(8);
      expect(lateral).toBeLessThan(14);
    }
    expect(mulberry32(1)()).not.toBe(mulberry32(2)());
  });
});

describe("car physics", async () => {
  const { newCar, stepCar, carLocalMatrix } = await import("../src/car");
  const straight = () => new Trajectory(Array.from({ length: 201 }, (_, i) => ({ s_m: i, pos: [0, i, 0] as Vec3, forward: [0, 1, 0] as Vec3 })));
  const none = { throttle: false, reverse: false, left: false, right: false, handbrake: false };
  const run = (st: any, inp: any, secs: number, traj: Trajectory, lim = 8) => {
    for (let t = 0; t < secs; t += 1 / 60) stepCar(st, inp, 1 / 60, traj, lim);
    return st;
  };

  it("accelerates north along the path and coasts down", () => {
    const traj = straight();
    const st = run(newCar(traj, 10), { ...none, throttle: true }, 3, traj);
    expect(st.speed).toBeGreaterThan(10);
    expect(st.pos[1]).toBeGreaterThan(20);
    expect(Math.abs(st.pos[0])).toBeLessThan(0.01);
    const v = st.speed;
    run(st, none, 1, traj);
    expect(st.speed).toBeLessThan(v);
  });

  it("steering left turns counter-clockwise (compass heading decreases)", () => {
    const traj = straight();
    const st = run(newCar(traj, 10), { ...none, throttle: true, left: true }, 1.5, traj);
    expect(st.heading).toBeGreaterThan(180); // wrapped below 0 -> west of north
    expect(st.pos[0]).toBeLessThan(0);
  });

  it("scrapes along the strip edge and stops at the end of the path", () => {
    const traj = straight();
    const st = run(newCar(traj, 10), { ...none, throttle: true, right: true }, 4, traj, 6);
    expect(Math.abs(st.pos[0])).toBeLessThanOrEqual(6.001);
    const end = newCar(traj, 195);
    run(end, { ...none, throttle: true }, 5, traj);
    expect(end.pos[1]).toBeLessThanOrEqual(200.01);
    expect(end.speed).toBe(0);
  });

  it("model matrix points +X along the heading", () => {
    const m = carLocalMatrix({ pos: [1, 2, 3], heading: 90, speed: 0, steer: 0, scraping: false });
    close([m[0], m[1]], [1, 0], 1e-9); // heading 90 = east
    close([m[12], m[13], m[14]], [1, 2, 3]);
  });
});

describe("car wall contact", async () => {
  const { newCar, stepCar } = await import("../src/car");
  it("slides along the strip edge instead of sticking", () => {
    const traj = new Trajectory(Array.from({ length: 301 }, (_, i) => ({ s_m: i, pos: [0, i, 0] as Vec3, forward: [0, 1, 0] as Vec3 })));
    const st = newCar(traj, 10);
    const inp = { throttle: true, reverse: false, left: false, right: false, handbrake: false };
    for (let t = 0; t < 3; t += 1 / 60) stepCar(st, inp, 1 / 60, traj, 6);
    st.heading = 60; // aim hard at the right-hand wall
    for (let t = 0; t < 3; t += 1 / 60) stepCar(st, inp, 1 / 60, traj, 6);
    expect(st.pos[0]).toBeLessThanOrEqual(6.001);
    expect(st.speed).toBeGreaterThan(8);           // kept most of its speed
    expect(Math.min(st.heading, 360 - st.heading)).toBeLessThan(10); // nose realigned with the road
  });
});
