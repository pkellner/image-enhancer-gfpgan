import 'dotenv/config';
import fastify from 'fastify';
import fastifyStatic from '@fastify/static';
import { spawn } from 'child_process';
import { promises as fs } from 'fs';
import { existsSync } from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = fastify({ logger: true, bodyLimit: 26 * 1024 * 1024 });

const ROOT = path.resolve(process.cwd());
const OUTPUTS_DIR = path.join(ROOT, 'outputs');
const JOBS_DIR = path.join(ROOT, 'jobs');
function resolvePythonBin(): string {
  const envBin = process.env.PYTHON_BIN;
  if (envBin && (existsSync(envBin) || !envBin.includes('/'))) {
    // If it's an absolute/relative path that exists, or a bare command (no slash), use it
    console.log('[python] using process.env.PYTHON_BIN:', envBin);
    return envBin;
  }
  const venvBin = path.join(ROOT, '.venv', 'bin', 'python');
  const venvExists = existsSync(venvBin);
  console.log('[python] venv candidate:', venvBin, 'exists?', venvExists);
  if (venvExists) return venvBin;
  // Fallbacks rely on PATH inside the container/host
  console.log('[python] falling back to "python3" on PATH');
  return 'python3'; // will resolve to system python3, or fail back to PATH error
}
const PYTHON_BIN = resolvePythonBin();
console.log('[startup] PATH =', process.env.PATH);
console.log('[startup] process.env.PYTHON_BIN =', process.env.PYTHON_BIN);
console.log('[startup] resolved PYTHON_BIN =', PYTHON_BIN);
const RUNNER = path.join(ROOT, 'python', 'gfpgan_runner.py');
const TIMEOUT_MS = Number(process.env.PREDICTION_TIMEOUT_MS || 120000);

async function ensureDirs() {
  await fs.mkdir(OUTPUTS_DIR, { recursive: true });
  await fs.mkdir(JOBS_DIR, { recursive: true });
}

await ensureDirs();

await app.register(fastifyStatic, {
  root: OUTPUTS_DIR,
  prefix: '/outputs/',
  decorateReply: false
});

await app.register(fastifyStatic, {
  root: path.join(ROOT, 'public'),
  prefix: '/',
  decorateReply: false
});

// Serve index.html at root
app.get('/', async (_req, reply) => {
  const indexPath = path.join(ROOT, 'public', 'index.html');
  return reply.type('text/html').send(await fs.readFile(indexPath, 'utf8'));
});

app.addHook('onRequest', async (req, _reply) => {
  (req as any).startTime = process.hrtime.bigint();
});

app.addHook('onResponse', async (req, reply) => {
  const start = (req as any).startTime as bigint | undefined;
  if (start) {
    const durMs = Number((process.hrtime.bigint() - start) / 1_000_000n);
    req.log.info({ method: req.method, url: req.url, statusCode: reply.statusCode, durationMs: durMs }, 'request');
  }
});

function isoNow(): string {
  return new Date().toISOString();
}

function safeUUID(): string {
  // Use built-in crypto.randomUUID if available
  // Fallback to timestamp + random
  try {
    return (globalThis as any).crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  } catch {
    return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  }
}

type PredictionInput = {
  img: string;
  version?: string;
  scale?: number;
  weight?: number;
  bg_upsampler?: 'none' | 'realesrgan';
  denoise_strength?: number;
};

type PredictionRecord = {
  id: string;
  status: 'succeeded' | 'failed' | 'canceled' | 'processing';
  created_at: string;
  urls: { get: string; cancel: string };
  output?: string;
  error?: string;
  metrics?: Record<string, any>;
};

app.post('/v1/predictions', async (req, reply) => {
  const body = (req.body ?? {}) as any;
  const input: PredictionInput | undefined = body?.input;
  if (!input || typeof input.img !== 'string') {
    const id = safeUUID();
    const record: PredictionRecord = {
      id,
      status: 'failed',
      created_at: isoNow(),
      urls: { get: `/v1/predictions/${id}`, cancel: `/v1/predictions/${id}/cancel` },
      error: 'input.img (data URL) is required'
    };
    await fs.writeFile(path.join(JOBS_DIR, `${id}.json`), JSON.stringify(record, null, 2));
    return reply.code(200).send(record);
  }

  // Enforce 20MB limit for input image based on base64 length
  try {
    const b64 = String(input.img).split(',')[1] || '';
    const approxBytes = Math.floor((b64.length * 3) / 4) - (b64.endsWith('==') ? 2 : b64.endsWith('=') ? 1 : 0);
    const maxBytes = 20 * 1024 * 1024;
    if (approxBytes > maxBytes) {
      const id = safeUUID();
      const record: PredictionRecord = {
        id,
        status: 'failed',
        created_at: isoNow(),
        urls: { get: `/v1/predictions/${id}`, cancel: `/v1/predictions/${id}/cancel` },
        error: `input image exceeds 20MB limit (approx ${approxBytes} bytes)`
      };
      await fs.writeFile(path.join(JOBS_DIR, `${id}.json`), JSON.stringify(record, null, 2));
      return reply.code(200).send(record);
    }
  } catch {}

  const id = safeUUID();
  const createdAt = isoNow();
  const inputPath = path.join(JOBS_DIR, `${id}-input.json`);
  // Collect basic request metrics
  const reqStarted = Date.now();
  const b64 = String(input.img).split(',')[1] || '';
  const approxBytes = Math.floor((b64.length * 3) / 4) - (b64.endsWith('==') ? 2 : b64.endsWith('=') ? 1 : 0);
  const inputMime = String(input.img).split(',')[0]?.split(':')[1]?.split(';')[0] || 'unknown';
  const recordBase: PredictionRecord = {
    id,
    status: 'processing',
    created_at: createdAt,
    urls: { get: `/v1/predictions/${id}`, cancel: `/v1/predictions/${id}/cancel` }
  };
  await fs.writeFile(inputPath, JSON.stringify({ version: body?.version ?? 'local-gfpgan', input }, null, 2));

  const args = [RUNNER, '--job', id, '--json', inputPath, '--out', OUTPUTS_DIR];
  console.log('[spawn] cmd:', PYTHON_BIN, 'args:', JSON.stringify(args));
  const child = spawn(PYTHON_BIN, args, { cwd: ROOT });

  let stdout = '';
  let stderr = '';
  let timedOut = false;
  const cpuStart = process.cpuUsage();
  child.stdout.setEncoding('utf8');
  child.stdout.on('data', (d) => { stdout += String(d); });
  child.stderr.setEncoding('utf8');
  child.stderr.on('data', (d) => { stderr += String(d); });

  const runnerStarted = Date.now();
  const killer = setTimeout(() => {
    timedOut = true;
    try { child.kill('SIGKILL'); } catch {}
  }, TIMEOUT_MS);

  const exitCode: number = await new Promise((resolve) => {
    child.on('error', (err: any) => {
      try { console.error('[spawn:error]', err?.message || err); } catch {}
      stderr += `\nspawn error: ${err?.message || String(err)}`;
      resolve(-127);
    });
    child.on('close', (code) => resolve(code ?? 0));
  });
  clearTimeout(killer);
  const runnerEnded = Date.now();
  const cpuDelta = process.cpuUsage(cpuStart);

  if (timedOut) {
    const failed: PredictionRecord = { ...recordBase, status: 'failed', error: `runner timed out after ${TIMEOUT_MS} ms` };
    await fs.writeFile(path.join(JOBS_DIR, `${id}.json`), JSON.stringify(failed, null, 2));
    return reply.code(200).send(failed);
  }

  if (exitCode !== 0) {
    const failed: PredictionRecord = { ...recordBase, status: 'failed', error: stderr.trim() || `runner exited with code ${exitCode}`,
      metrics: {
        inputBytesApprox: approxBytes,
        inputMime,
        runnerExitCode: exitCode,
        runnerDurationMs: runnerEnded - runnerStarted,
        totalDurationMs: Date.now() - reqStarted,
      }
    };
    await fs.writeFile(path.join(JOBS_DIR, `${id}.json`), JSON.stringify(failed, null, 2));
    return reply.code(200).send(failed);
  }

  const filename = stdout.trim().split(/\r?\n/).pop() || '';
  const outPath = path.isAbsolute(filename) ? filename : path.join(OUTPUTS_DIR, filename);

  let ok = false;
  try {
    const st = await fs.stat(outPath);
    ok = st.isFile();
  } catch {}

  if (!ok) {
    const failed: PredictionRecord = { ...recordBase, status: 'failed', error: 'output file missing after success',
      metrics: {
        inputBytesApprox: approxBytes,
        inputMime,
        runnerExitCode: exitCode,
        runnerDurationMs: runnerEnded - runnerStarted,
        totalDurationMs: Date.now() - reqStarted,
      }
    };
    await fs.writeFile(path.join(JOBS_DIR, `${id}.json`), JSON.stringify(failed, null, 2));
    return reply.code(200).send(failed);
  }

  const outputUrlPath = `/outputs/${path.basename(outPath)}`;
  // derive device, dimensions, and METRICS key=val pairs from runner logs
  const deviceMatch = /Initializing GFPGAN with device:\s*(\w+)/i.exec(stderr);
  const device = deviceMatch?.[1] || 'unknown';
  const dimsMatch = /METRICS\s+input_w=(\d+)\s+input_h=(\d+)\s+output_w=(\d+)\s+output_h=(\d+)/i.exec(stderr);
  const inputW = dimsMatch ? Number(dimsMatch[1]) : undefined;
  const inputH = dimsMatch ? Number(dimsMatch[2]) : undefined;
  const outputW = dimsMatch ? Number(dimsMatch[3]) : undefined;
  const outputH = dimsMatch ? Number(dimsMatch[4]) : undefined;
  const extra: Record<string, any> = {};
  stderr.split(/\r?\n/).forEach((line) => {
    const idx = line.indexOf('METRICS');
    if (idx >= 0) {
      const rest = line.slice(idx + 7).trim();
      rest.split(/\s+/).forEach((kv) => {
        const eq = kv.indexOf('=');
        if (eq > 0) {
          const k = kv.slice(0, eq);
          const v = kv.slice(eq + 1);
          const num = Number(v);
          extra[k] = isNaN(num) ? v : num;
        }
      });
    }
  });
  let outputBytes = 0;
  try { const st = await fs.stat(outPath); outputBytes = st.size; } catch {}
  const succeeded: PredictionRecord = { ...recordBase, status: 'succeeded', output: outputUrlPath,
    metrics: {
      inputBytesApprox: approxBytes,
      inputMime,
      outputBytes,
      device,
      inputWidth: inputW,
      inputHeight: inputH,
      outputWidth: outputW,
      outputHeight: outputH,
      scale: input.scale ?? 1,
      weight: input.weight ?? 0.9,
      bg_upsampler: input.bg_upsampler ?? 'none',
      denoise_strength: (input as any).denoise_strength ?? 0,
      emphasize_face: (input as any).emphasize_face ?? false,
      restore_old_photo: (input as any).restore_old_photo ?? false,
      color_correction: (input as any).color_correction ?? false,
      sharpen_strength: (input as any).sharpen_strength ?? 0,
      bg_model: (input as any).bg_model ?? undefined,
      bg_tile: (input as any).bg_tile ?? undefined,
      runnerExitCode: exitCode,
      runnerDurationMs: runnerEnded - runnerStarted,
      totalDurationMs: Date.now() - reqStarted,
      serverRssMB: Math.round(process.memoryUsage().rss / (1024 * 1024)),
      serverCpuUserMs: Math.round(cpuDelta.user / 1000),
      serverCpuSystemMs: Math.round(cpuDelta.system / 1000),
      ...extra,
    }
  };
  await fs.writeFile(path.join(JOBS_DIR, `${id}.json`), JSON.stringify(succeeded, null, 2));
  return reply.code(200).send(succeeded);
});

app.get('/v1/predictions/:id', async (req, reply) => {
  const { id } = req.params as { id: string };
  const p = path.join(JOBS_DIR, `${id}.json`);
  try {
    const txt = await fs.readFile(p, 'utf8');
    const obj = JSON.parse(txt);
    return reply.code(200).send(obj);
  } catch (err: any) {
    return reply.code(404).send({ error: 'not found' });
  }
});

app.post('/v1/predictions/:id/cancel', async (req, reply) => {
  const { id } = req.params as { id: string };
  const p = path.join(JOBS_DIR, `${id}.json`);
  try {
    const txt = await fs.readFile(p, 'utf8');
    const obj = JSON.parse(txt) as PredictionRecord;
    if (obj.status === 'processing') {
      obj.status = 'canceled';
      await fs.writeFile(p, JSON.stringify(obj, null, 2));
      return reply.code(200).send(obj);
    }
    return reply.code(200).send(obj);
  } catch {
    // If processing and not yet written, just synthesize a canceled response
    const record: PredictionRecord = {
      id,
      status: 'canceled',
      created_at: isoNow(),
      urls: { get: `/v1/predictions/${id}`, cancel: `/v1/predictions/${id}/cancel` }
    };
    return reply.code(200).send(record);
  }
});

const PORT = Number(process.env.PORT || 9200);
app.listen({ port: PORT, host: '0.0.0.0' }).then(() => {
  app.log.info({ port: PORT }, 'server started');
}).catch((err) => {
  app.log.error(err, 'failed to start');
  process.exit(1);
});


