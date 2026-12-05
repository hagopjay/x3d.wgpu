// The host in a Worker: a browser module Worker or a Node worker_thread. Post a job, get its result.
import { runJob } from './x3d-script-host.mjs';

if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof window === 'undefined' && !globalThis.process?.versions?.node) {
  self.onmessage = async (e) => self.postMessage(await runJob(e.data));
} else {
  const { parentPort } = await import('node:worker_threads');
  parentPort.on('message', async (job) => parentPort.postMessage(await runJob(job)));
}
