/**
 * PlayCanvas splat benchmark page (bench.html). Loads the same pruned SH2 splats Cesium shows
 * (public/bench/trackB.sog, built by work/bench/prep.py + splat-transform), and replays the
 * street drive the Cesium benchmark uses: eye 1.8 m above the road line, 60° horizontal FOV, 10 m/s.
 *
 *   ?run=1                 drive the whole path, result in window.__bench and the HUD
 *   ?s=120&lat=3&yaw=40    still frame: path distance s, lateral offset (m, + = right), yaw (deg, + = right)
 *   ?device=webgl2         force WebGL2 (default: WebGPU when available)
 */
import * as pc from "playcanvas";
import { BENCH_SPEED_MPS, gpuName, report, summarize } from "./bench_stats";

interface TrajPoint { s_m: number; pos: [number, number, number]; forward: [number, number, number] }

const q = new URLSearchParams(location.search);
const corridor = q.get("corridor") ?? "jakarta_360_test";
const splatUrl = q.get("splats") ?? `${import.meta.env.BASE_URL}bench/trackB.sog`;
const hud = document.getElementById("hud")!;
const EYE = 1.8;
const SPEED = Number(q.get("speed") ?? BENCH_SPEED_MPS);

/** ENU (x east, y north, z up) -> PlayCanvas Y-up (x, z, -y); matches the splat entity's -90° X rotation. */
const toPc = (e: number, n: number, u: number) => new pc.Vec3(e, u, -n);

function sample(traj: TrajPoint[], s: number) {
  s = Math.max(0, Math.min(traj[traj.length - 1].s_m, s));
  let i = 1;
  while (i < traj.length - 1 && traj[i].s_m < s) i++;
  const a = traj[i - 1], b = traj[i];
  const t = (s - a.s_m) / Math.max(1e-6, b.s_m - a.s_m);
  const lerp = (x: number[], y: number[]) => x.map((v, k) => v + (y[k] - v) * t);
  const pos = lerp(a.pos, b.pos);
  const f = lerp(a.forward, b.forward);
  const l = Math.hypot(f[0], f[1]) || 1;
  return { pos, fwd: [f[0] / l, f[1] / l] };
}

/** Camera on the path at s, shifted `lat` m to the right, turned `yawDeg` right and `pitchDeg` up. */
function place(cam: pc.Entity, traj: TrajPoint[], s: number, lat = 0, yawDeg = 0, pitchDeg = -3): void {
  const { pos, fwd } = sample(traj, s);
  const right = [fwd[1], -fwd[0]];
  const e = pos[0] + right[0] * lat, n = pos[1] + right[1] * lat, u = pos[2] + EYE;
  const y = (yawDeg * Math.PI) / 180, p = (pitchDeg * Math.PI) / 180;
  // rotate forward clockwise (to the right) by yaw in the EN plane
  const de = fwd[0] * Math.cos(y) + right[0] * Math.sin(y);
  const dn = fwd[1] * Math.cos(y) + right[1] * Math.sin(y);
  cam.setPosition(toPc(e, n, u));
  cam.lookAt(toPc(e + de * Math.cos(p), n + dn * Math.cos(p), u + Math.sin(p)));
}

async function main(): Promise<void> {
  const manifest = await (await fetch(`${import.meta.env.BASE_URL}corridors/${corridor}/corridor_manifest.json`)).json();
  const traj: TrajPoint[] = manifest.trajectory_enu;
  const length = traj[traj.length - 1].s_m;

  const canvas = document.getElementById("c") as HTMLCanvasElement;
  const forced = q.get("device");
  const device = await pc.createGraphicsDevice(canvas, {
    deviceTypes: forced === "webgl2" ? [pc.DEVICETYPE_WEBGL2] : [pc.DEVICETYPE_WEBGPU, pc.DEVICETYPE_WEBGL2],
    antialias: false,
  });
  const opts = new pc.AppOptions();
  opts.graphicsDevice = device;
  opts.componentSystems = [pc.CameraComponentSystem, pc.GSplatComponentSystem];
  opts.resourceHandlers = [pc.TextureHandler, pc.GSplatHandler];
  const app = new pc.AppBase(canvas);
  app.init(opts);
  const size = Number(q.get("size") ?? 0);
  if (size) {
    canvas.style.width = canvas.style.height = `${size}px`;
    app.setCanvasFillMode(pc.FILLMODE_NONE, size, size);
  } else app.setCanvasFillMode(pc.FILLMODE_FILL_WINDOW);
  app.setCanvasResolution(pc.RESOLUTION_AUTO);
  window.addEventListener("resize", () => app.resizeCanvas());
  app.start();
  (window as any).pcApp = app;

  const cam = new pc.Entity("camera");
  cam.addComponent("camera", { clearColor: new pc.Color(0.875, 0.902, 0.933), fov: 60, horizontalFov: true, nearClip: 0.1, farClip: 3000 });
  app.root.addChild(cam);

  const t0 = performance.now();
  const asset = new pc.Asset("trackB", "gsplat", { url: splatUrl });
  app.assets.add(asset);
  await new Promise<void>((res, rej) => {
    asset.ready(() => res());
    asset.on("error", (e: unknown) => rej(e));
    app.assets.load(asset);
  });
  const loadMs = performance.now() - t0;
  const splats = new pc.Entity("splats");
  splats.addComponent("gsplat", { asset });
  splats.setEulerAngles(-90, 0, 0);
  app.root.addChild(splats);

  const info = `PlayCanvas ${pc.version} · ${device.deviceType} · ${canvas.width}×${canvas.height} · load ${(loadMs / 1000).toFixed(1)} s`;
  // ?size=768&views=1: window.setView("px,py,pz,fx,fy,fz,ux,uy,uz", fovDeg) poses the camera in ENU (renders for scripts/difix_views.py)
  (window as any).setView = (v: string, fov = 90) => {
    const [px, py, pz, fx, fy, fz, ux, uy, uz] = v.split(",").map(Number);
    cam.camera!.fov = fov;
    cam.setPosition(toPc(px, py, pz));
    cam.lookAt(toPc(px + fx, py + fy, pz + fz), toPc(ux, uy, uz));
  };
  if (q.has("views")) { hud.style.display = "none"; (window as any).__ready = true; return; }
  const still = q.has("s");
  place(cam, traj, Number(q.get("s") ?? 0), Number(q.get("lat") ?? 0), Number(q.get("yaw") ?? 0), Number(q.get("pitch") ?? -3));
  hud.textContent = info;
  if (still) {
    // let the sort settle, then flag the frame ready for screenshots
    setTimeout(() => { hud.style.display = q.has("hud") ? "" : "none"; (window as any).__ready = true; }, 2500);
    return;
  }
  if (!q.has("run")) return;

  await new Promise((r) => setTimeout(r, 3000)); // warm-up: first sorts, shader compile
  const frames: number[] = [];
  let s = 0, last = performance.now();
  await new Promise<void>((done) => {
    const onUpdate = () => {
      const now = performance.now();
      const dt = now - last;
      last = now;
      frames.push(dt);
      s += (SPEED * dt) / 1000;
      if (s >= length) { app.off("update", onUpdate); done(); return; }
      place(cam, traj, s);
      if (frames.length % 30 === 0) hud.textContent = `${info}\ns ${s.toFixed(0)} / ${length.toFixed(0)} m · ${(1000 / median(frames.slice(-60))).toFixed(0)} FPS`;
    };
    app.on("update", onUpdate);
  });
  const result = summarize(frames, { engine: `playcanvas ${pc.version}`, device: device.deviceType, width: canvas.width, height: canvas.height, load_s: loadMs / 1000, gpu: gpuName() });
  (window as any).__bench = result;
  await report(result);
  hud.textContent = `${info}\n${JSON.stringify(result)}`;
}

function median(a: number[]): number {
  const s = [...a].sort((x, y) => x - y);
  return s[s.length >> 1] ?? 0;
}

main().catch((e) => { hud.textContent = `error: ${(e as Error).message ?? e}`; console.error(e); });
