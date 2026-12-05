import { defineConfig } from "vitest/config";
import { viteStaticCopy } from "vite-plugin-static-copy";

declare const process: { env: Record<string, string | undefined> }; // no @types/node in this package

const cesiumBuild = "node_modules/cesium/Build/Cesium";
// GitHub Pages serves a project site under /<repo>/: VITE_BASE=/<repo>/ npm run build
const base = process.env.VITE_BASE ?? "/";

export default defineConfig({
  base,
  define: { CESIUM_BASE_URL: JSON.stringify(`${base}cesium`) },
  plugins: [
    viteStaticCopy({
      targets: ["Workers", "ThirdParty", "Assets", "Widgets"].map((d) => ({
        src: `${cesiumBuild}/${d}`,
        rename: { stripBase: 4 },
        dest: "cesium",
      })),
    }),
  ],
  build: { chunkSizeWarningLimit: 6000 },
  test: { environment: "node", include: ["test/**/*.test.ts"] },
});
