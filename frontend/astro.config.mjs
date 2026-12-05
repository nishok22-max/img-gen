import { defineConfig } from "astro/config";

const gateway = "http://127.0.0.1:8080";

export default defineConfig({
  // The gateway's CSP is self-only: every script and stylesheet must be its own file.
  build: { inlineStylesheets: "never" },
  vite: {
    build: { assetsInlineLimit: 0 },
    server: { proxy: { "/api": gateway, "/images": gateway } },
  },
});
