
import { defineConfig } from 'vite';
import { resolve, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  base: process.env.BASE_PATH || '/',
  server: {
    port: 5173,
    open: '/index.html',
  },
  build: {
  rollupOptions: {
    input: {
      index: resolve(__dirname, 'index.html'),
      login: resolve(__dirname, 'pages/login.html'),
      signup: resolve(__dirname, 'pages/signup.html'),
      app: resolve(__dirname, 'pages/app.html'),
      verify: resolve(__dirname, 'pages/verify.html'),
    },
  },
},
});
