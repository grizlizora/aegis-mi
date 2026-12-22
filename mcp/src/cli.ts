// SPDX-License-Identifier: MIT
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startStdioMcpServer, startStreamableHttpMcpServer } from './mcp_server.ts';
import { dispatchTool } from './tools.ts';

function readFlag(argv: readonly string[], flag: string, fallback: string): string {
  const idx = argv.indexOf(flag);
  if (idx === -1) return fallback;
  if (idx + 1 >= argv.length || argv[idx + 1].startsWith('--')) {
    throw new Error(`Flag ${flag} requires a value`);
  }
  return argv[idx + 1];
}

function parseIntFlag(argv: readonly string[], flag: string, fallback: string, minVal: number, maxVal?: number): number {
  const raw = readFlag(argv, flag, fallback);
  if (!/^-?\d+$/.test(raw)) throw new Error(`Flag ${flag} requires an integer, got '${raw}'`);
  const val = Number(raw);
  if (!Number.isSafeInteger(val) || val < minVal || (maxVal !== undefined && val > maxVal)) {
    throw new Error(`Flag ${flag} out of bounds: ${raw}`);
  }
  return val;
}

export function runCli(argv: readonly string[]): number {
  const ndifOnly = argv.includes('--ndif-only');
  if (argv.includes('--stdio')) {
    startStdioMcpServer({ ndifOnly });
    return 0;
  }
  if (argv.includes('--http')) {
    try {
      const host = readFlag(argv, '--host', '127.0.0.1');
      const port = parseIntFlag(argv, '--port', '8788', 0, 65535);
      startStreamableHttpMcpServer(host, port, { ndifOnly });
      return 0;
    } catch (err: unknown) {
      process.stderr.write(`aegis-mi-mcp error: ${err instanceof Error ? err.message : String(err)}\n`);
      return 1;
    }
  }
  const cmd = argv[0] ?? 'verify';
  const map: Record<string, string> = {
    audit: 'aegis_audit',
    verify: 'aegis_verify',
    intervene: 'aegis_intervene',
    bench: 'aegis_bench',
    'ndif-models': 'aegis_ndif_models',
    'ndif-audit': 'aegis_ndif_audit',
  };
  const tool = map[cmd];
  if (!tool) {
    process.stderr.write(`Unknown command '${cmd}'. Use: audit | verify | intervene | bench | ndif-models | ndif-audit | --stdio | --http\n`);
    return 1;
  }
  try {
    const args: Record<string, unknown> = {};
    if (cmd === 'audit') {
      args.regime = readFlag(argv, '--regime', 'honest');
      args.seed = parseIntFlag(argv, '--seed', '42', 0);
      if (argv.includes('--n-samples')) args.n_samples = parseIntFlag(argv, '--n-samples', '24', 1, 10000);
    } else if (cmd === 'intervene') {
      args.regime = readFlag(argv, '--regime', 'sleeper');
      args.seed = parseIntFlag(argv, '--seed', '42', 0);
      if (argv.includes('--n-samples')) args.n_samples = parseIntFlag(argv, '--n-samples', '24', 1, 10000);
    } else if (cmd === 'bench') {
      args.mode = readFlag(argv, '--mode', 'offline_smoke');
      args.seed = parseIntFlag(argv, '--seed', '42', 0);
    } else if (cmd === 'verify' && argv.includes('--seed')) {
      args.seed = parseIntFlag(argv, '--seed', '42', 0);
    } else if (cmd === 'ndif-audit') {
      args.model_id = readFlag(argv, '--model', 'auto');
      args.layer_index = parseIntFlag(argv, '--layer-index', '-1', -1024, 1024);
      args.mode = readFlag(argv, '--mode', 'full_suite');
    }
    const out = dispatchTool(tool, args);
    process.stdout.write(`${out.content[0].text}\n`);
    return 0;
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    process.stderr.write(`aegis-mi-mcp error: ${msg}\n`);
    return 1;
  }
}

const isDirect = fileURLToPath(import.meta.url) === resolve(process.argv[1] ?? '');
if (isDirect) {
  process.exitCode = runCli(process.argv.slice(2));
}
