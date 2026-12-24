import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// In dev, `npm run dev` serves the app and forwards /api to `diffforge serve`
// on its default port, so both run side by side without CORS.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
  build: {
    outDir: "dist",
    // Every asset is bundled; nothing is fetched from a CDN at runtime.
    assetsInlineLimit: 0,
    // three.js alone is about 600 kB minified; one bundle is fine for a local tool.
    chunkSizeWarningLimit: 1000,
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
