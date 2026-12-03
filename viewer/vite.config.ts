import { defineConfig } from "vitest/config";
import { viteStaticCopy } from "vite-plugin-static-copy";

const cesiumBuild = "node_modules/cesium/Build/Cesium";

export default defineConfig({
  define: { CESIUM_BASE_URL: JSON.stringify("/cesium") },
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
