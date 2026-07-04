// fake-vite: emulate Vite dev server's stdin raw-mode + a listening socket.
import net from 'node:net';

const NAME = 'app-b';
const PORT = 9102;

// Vite calls bindCLIShortcuts() which does process.stdin.setRawMode(true)
// when stdin is a TTY and CI is unset. Mirror that here.
if (process.stdin.isTTY) {
  try { process.stdin.setRawMode(true); } catch {}
  process.stdin.resume();
  process.stdin.on('data', () => {}); // consume keypresses like Vite does
}

const server = net.createServer((s) => s.end('ok\n'));
server.listen(PORT, () => console.log(`[${NAME}] listening on :${PORT}`));

function shutdown(sig) {
  console.log(`[${NAME}] got ${sig}, closing`);
  try { if (process.stdin.isTTY) process.stdin.setRawMode(false); } catch {}
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 500).unref();
}
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));

// keep the event loop alive
setInterval(() => {}, 1 << 30);
