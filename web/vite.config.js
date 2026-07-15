import { defineConfig } from 'vite';

// El API de FastAPI corre aparte (uvicorn api.main:app --port 8000). En dev
// proxeamos /api para que el navegador vea un mismo origen y no haya CORS.
export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: process.env.VITE_PROXY_TARGET ?? 'http://localhost:8000',
        changeOrigin: true
      }
    }
  },
  build: {
    outDir: 'dist',
    sourcemap: true
  }
});
