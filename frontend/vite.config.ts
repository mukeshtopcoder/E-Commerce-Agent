import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    // The API is proxied rather than called cross-origin. It makes the
    // session cookie same-origin in development, which removes a whole
    // category of "works in Postman, not in the browser" problems.
    // The backend still restricts CORS, for anyone not using this proxy.
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
});
