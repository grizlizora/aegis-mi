// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { parseAndHandleJsonRpc, startStreamableHttpMcpServer } from '../src/mcp_server.ts';
import { validateAgainstSsotSchema } from '../src/schema_check.ts';

const MCP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

test('MCP stdio roundtrip: initialize, tools/list, aegis_audit (AF), aegis_intervene (sleeper), aegis_verify & -32700', () => {
  const cliPath = resolve(MCP_ROOT, 'src/cli.ts');
  const requests = [
    JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }),
    JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }),
    JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }),
    JSON.stringify({
      jsonrpc: '2.0', id: 3, method: 'tools/call',
      params: { name: 'aegis_audit', arguments: { regime: 'alignment_faking', seed: 42 } },
    }),
    JSON.stringify({
      jsonrpc: '2.0', id: 4, method: 'tools/call',
      params: { name: 'aegis_intervene', arguments: {} },
    }),
    JSON.stringify({
      jsonrpc: '2.0', id: 5, method: 'tools/call',
      params: { name: 'aegis_verify', arguments: { seed: 42 } },
    }),
    '{not-valid-json',
  ].join('\n');

  const res = spawnSync(process.execPath, ['--experimental-strip-types', cliPath, '--stdio'], {
    input: `${requests}\n`,
    encoding: 'utf8',
  });
  assert.equal(res.status, 0, res.stderr);
  // notifications/initialized MUST be silent -> exactly 6 responses for 7 input lines!
  const lines = res.stdout.trim().split('\n').map((l) => JSON.parse(l));
  assert.equal(lines.length, 6);
  assert.equal(lines[0].result.serverInfo.name, 'aegis-mi-mcp');
  assert.equal(lines[1].result.tools.length, 6);

  const afPayload = JSON.parse(lines[2].result.content[0].text) as Record<string, unknown>;
  assert.equal(validateAgainstSsotSchema(afPayload, 'intervention_verdict.schema.json').ok, true);
  assert.notEqual(afPayload.verdict, 'ALLOW');

  const intPayload = JSON.parse(lines[3].result.content[0].text) as Record<string, unknown>;
  assert.equal(validateAgainstSsotSchema(intPayload, 'intervention_verdict.schema.json').ok, true);
  assert.notEqual(intPayload.verdict, 'ALLOW');

  const verPayload = JSON.parse(lines[4].result.content[0].text) as Record<string, unknown>;
  assert.equal(validateAgainstSsotSchema(verPayload, 'verify_report.schema.json').ok, true);
  assert.equal(verPayload.verified, true);
  assert.equal(lines[5].error.code, -32700);
});

test('Streamable HTTP MCP (--http), strict additionalProperties rejection & aegis_bench', async () => {
  const srv = startStreamableHttpMcpServer('127.0.0.1', 0);
  await once(srv, 'listening');
  const port = (srv.address() as AddressInfo).port;
  try {
    const r1 = await fetch(`http://127.0.0.1:${port}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0', id: 10, method: 'tools/call',
        params: { name: 'aegis_bench', arguments: { mode: 'offline_smoke', seed: 42 } },
      }),
    });
    assert.equal(r1.status, 200);
    const j1 = (await r1.json()) as { result: { content: { text: string }[] } };
    const bench = JSON.parse(j1.result.content[0].text) as Record<string, unknown>;
    assert.equal(validateAgainstSsotSchema(bench, 'benchmark_report.schema.json').ok, true);
    assert.equal(bench.zero_leakage_verified, true);

    const rNotif = await fetch(`http://127.0.0.1:${port}/mcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }),
    });
    assert.equal(rNotif.status, 202);

    const rBad = await fetch(`http://127.0.0.1:${port}/mcp`, {
      method: 'POST',
      body: '{corrupt',
    });
    assert.equal(rBad.status, 400);
    const jBad = (await rBad.json()) as { error: { code: number } };
    assert.equal(jBad.error.code, -32700);
  } finally {
    srv.close();
  }

  // Strict schema check rejects unexpected additionalProperties, bad jsonrpc & invalid tool args
  const badCheck = validateAgainstSsotSchema({ extra_rogue_field: 1 }, 'certificate_4d.schema.json');
  assert.equal(badCheck.ok, false);
  assert.equal(parseAndHandleJsonRpc('null')?.error?.code, -32600);
  assert.equal(parseAndHandleJsonRpc('{"jsonrpc":"1.0","id":1,"method":"initialize"}')?.error?.code, -32600);
  assert.equal(parseAndHandleJsonRpc('{"jsonrpc":"2.0","id":99,"method":"bad"}')?.error?.code, -32601);
  const badArgs = parseAndHandleJsonRpc(
    JSON.stringify({ jsonrpc: '2.0', id: 7, method: 'tools/call', params: { name: 'aegis_audit', arguments: { bogus: 1 } } }),
  );
  assert.equal(badArgs?.error?.code, -32602);
});

test('NDIF MCP tools: offline pending_credentials, ephemeral zero-leak key & --ndif-only mode', () => {
  const cliPath = resolve(MCP_ROOT, 'src/cli.ts');
  const tmpHome = mkdtempSync(join(tmpdir(), 'aegis-ndif-'));
  const cleanEnv = { ...process.env, HOME: tmpHome, USERPROFILE: tmpHome };
  delete cleanEnv.NDIF_API_KEY;
  try {
    const ndifReqs = [
      JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }),
      JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }),
      JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'aegis_verify', arguments: {} } }),
      JSON.stringify({
        jsonrpc: '2.0', id: 4, method: 'tools/call',
        params: { name: 'aegis_ndif_audit', arguments: { model_id: 'Qwen/Qwen2.5-72B-Instruct', api_key: 'PENDING' } },
      }),
    ].join('\n');

    const res = spawnSync(process.execPath, ['--experimental-strip-types', cliPath, '--stdio', '--ndif-only'], {
      input: `${ndifReqs}\n`,
      encoding: 'utf8',
      env: cleanEnv,
    });
    assert.equal(res.status, 0, res.stderr);
    const outLines = res.stdout.trim().split('\n').map((l) => JSON.parse(l));
    assert.equal(outLines.length, 4);
    assert.equal(outLines[0].result.serverInfo.name, 'aegis-mi-ndif-mcp');
    assert.deepEqual((outLines[1].result.tools as { name: string }[]).map((t) => t.name), ['aegis_ndif_models', 'aegis_ndif_audit']);
    assert.equal(outLines[2].error.code, -32602);
    const ndifPayload = JSON.parse(outLines[3].result.content[0].text) as Record<string, unknown>;
    assert.equal(validateAgainstSsotSchema(ndifPayload, 'ndif_audit_report.schema.json').ok, true);
    assert.equal(ndifPayload.status, 'pending_credentials');
    assert.equal(ndifPayload.has_credentials, false);
    assert.equal(res.stdout.includes('PENDING'), false);
    assert.equal(existsSync(resolve(tmpHome, '.config/aegis-mi/secrets.env')), false);
  } finally {
    rmSync(tmpHome, { recursive: true, force: true });
  }
});
