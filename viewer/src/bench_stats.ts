/** Frame-time summary shared by the Cesium and PlayCanvas street-drive benchmarks. */
export function summarize(frames: number[], extra: Record<string, unknown> = {}) {
  const s = [...frames].sort((a, b) => a - b);
  const pick = (p: number) => s[Math.min(s.length - 1, Math.floor(p * s.length))] ?? 0;
  return {
    ...extra,
    frames: s.length,
    median_fps: +(1000 / pick(0.5)).toFixed(1),
    p95_frame_ms: +pick(0.95).toFixed(1),
    p1_fps: +(1000 / pick(0.99)).toFixed(1),
    mean_fps: s.length ? +((1000 * s.length) / s.reduce((a, b) => a + b, 0)).toFixed(1) : 0,
  };
}

export const BENCH_SPEED_MPS = 10;

/** WebGL renderer string, so every result records which GPU produced it. */
export function gpuName(): string {
  const gl = document.createElement("canvas").getContext("webgl2");
  const ext = gl?.getExtension("WEBGL_debug_renderer_info");
  return ext ? String(gl!.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : "unknown";
}

// read at load: the viewer later rewrites the URL to ?corridor=<id>
const startParams = new URLSearchParams(location.search);
export const benchRequested = startParams.has("bench");

/** `?report=<url>`: POST the result there (a harness collecting runs from a separate browser). */
export async function report(result: object): Promise<void> {
  const url = startParams.get("report");
  if (url) await fetch(url, { method: "POST", body: JSON.stringify(result) }).catch(() => undefined);
}
