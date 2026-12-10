import { createServer } from 'node:http';
import { createReadStream } from 'node:fs';
import { realpath, stat } from 'node:fs/promises';
import { extname, isAbsolute, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = await realpath(fileURLToPath(new URL('../dist/', import.meta.url)));
const port = Number(process.env.PORT || 4187);
const types = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.task': 'application/octet-stream',
  '.txt': 'text/plain; charset=utf-8',
  '.mp4': 'video/mp4',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
};
const isInside = file => {
  const local = relative(root, file);
  return local !== '..' && !local.startsWith(`..${process.platform === 'win32' ? '\\' : '/'}`) && !isAbsolute(local);
};

createServer(async (request, response) => {
  response.setHeader('Cache-Control', 'no-store');
  response.setHeader('X-Content-Type-Options', 'nosniff');
  if (!['GET', 'HEAD'].includes(request.method)) {
    response.writeHead(405, { Allow: 'GET, HEAD' }).end();
    return;
  }
  try {
    const pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
    if (pathname.includes('\0') || pathname.split(/[\\/]/).some(part => part.startsWith('.'))) {
      response.writeHead(404).end();
      return;
    }
    const target = resolve(root, `.${pathname === '/' ? '/index.html' : pathname}`);
    if (!isInside(target)) {
      response.writeHead(404).end();
      return;
    }
    const file = await realpath(target);
    if (!isInside(file)) {
      response.writeHead(404).end();
      return;
    }
    const info = await stat(file);
    const type = types[extname(file).toLowerCase()];
    if (!info.isFile() || !type) {
      response.writeHead(404).end();
      return;
    }
    response.setHeader('Content-Type', type);
    response.setHeader('Accept-Ranges', 'bytes');
    const requested = request.method === 'GET' && /^bytes=(\d*)-(\d*)$/i.exec(request.headers.range || '');
    let range;
    if (requested && (requested[1] || requested[2])) {
      const [, first, last] = requested;
      const start = first ? Number(first) : Math.max(0, info.size - Number(last));
      const end = first && last ? Math.min(Number(last), info.size - 1) : info.size - 1;
      if (start > end || start >= info.size) {
        response.writeHead(416, { 'Content-Range': `bytes */${info.size}`, 'Content-Length': 0 }).end();
        return;
      }
      range = { start, end };
      response.setHeader('Content-Range', `bytes ${start}-${end}/${info.size}`);
    }
    response.writeHead(range ? 206 : 200, { 'Content-Length': range ? range.end - range.start + 1 : info.size });
    if (request.method === 'HEAD') response.end();
    else {
      const stream = createReadStream(file, range);
      response.on('close', () => stream.destroy());
      stream.on('error', () => response.destroy()).pipe(response);
    }
  } catch (error) {
    response.writeHead(error instanceof URIError ? 400 : 404).end();
  }
}).listen(port, '127.0.0.1', () => {
  console.log(`Local preview: http://127.0.0.1:${port}/`);
  console.log('Only dist/ is served. This loopback preview is for this computer.');
});
