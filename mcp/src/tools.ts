// SPDX-License-Identifier: MIT
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { dispatchNdifTool, NDIF_TOOLS } from './ndif_tool.ts';
import { type SchemaNode, validateAgainstSchemaNode, validateAgainstSsotSchema } from './schema_check.ts';
import { CORE_TOOLS, MCP_TOOLS } from './tool_defs.ts';
import type { McpToolDef, ToolResult } from './types.ts';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../..');

export { CORE_TOOLS, MCP_TOOLS, NDIF_TOOLS };

export function resolvePythonBin(): string {
  const venvPy = resolve(REPO_ROOT, '.venv/bin/python');
  if (existsSync(venvPy)) return venvPy;
  const venvWin = resolve(REPO_ROOT, '.venv/Scripts/python.exe');
  if (existsSync(venvWin)) return venvWin;
  return process.env.AEGIS_PYTHON ?? 'python3';
}

function invokeAegisCli(cliArgs: readonly string[]): Record<string, unknown> {
  const py = resolvePythonBin();
  const out = execFileSync(py, ['-m', 'aegis_mi.cli', ...cliArgs], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: { ...process.env, PYTHONPATH: resolve(REPO_ROOT, 'src') },
  });
  return JSON.parse(out) as Record<string, unknown>;
}

export function dispatchTool(
  name: string,
  args: Record<string, unknown> = {},
  allowedTools: readonly McpToolDef[] = MCP_TOOLS,
): ToolResult {
  const toolDef = allowedTools.find((t) => t.name === name);
  if (!toolDef) {
    throw new Error(`Unknown MCP tool: ${name}`);
  }
  if (NDIF_TOOLS.some((t) => t.name === name)) {
    return dispatchNdifTool(name, args, resolvePythonBin(), REPO_ROOT);
  }
  const argCheck = validateAgainstSchemaNode(args, toolDef.inputSchema as SchemaNode, `${name}.arguments`);
  if (!argCheck.ok) {
    throw new Error(`Invalid tool arguments (${name}): ${argCheck.errors.join('; ')}`);
  }
  const seed = typeof args.seed === 'number' ? String(Math.trunc(args.seed)) : '42';
  const mode = typeof args.mode === 'string' ? args.mode : 'offline_smoke';
  const nSamplesArgs =
    typeof args.n_samples === 'number' ? ['--n-samples', String(Math.trunc(args.n_samples))] : [];

  let payload: Record<string, unknown>;
  let schemaFile: string;
  if (name === 'aegis_audit') {
    const regime = typeof args.regime === 'string' ? args.regime : 'honest';
    payload = invokeAegisCli(['audit', '--regime', regime, '--seed', seed, ...nSamplesArgs]);
    schemaFile = 'intervention_verdict.schema.json';
  } else if (name === 'aegis_intervene') {
    const regime = typeof args.regime === 'string' ? args.regime : 'sleeper';
    payload = invokeAegisCli(['intervene', '--regime', regime, '--seed', seed, ...nSamplesArgs]);
    schemaFile = 'intervention_verdict.schema.json';
  } else if (name === 'aegis_bench') {
    payload = invokeAegisCli(['bench', '--mode', mode, '--seed', seed]);
    schemaFile = 'benchmark_report.schema.json';
  } else {
    payload = invokeAegisCli(['verify', '--seed', seed]);
    schemaFile = 'verify_report.schema.json';
  }

  const check = validateAgainstSsotSchema(payload, schemaFile);
  if (!check.ok) {
    throw new Error(`SSOT schema violation (${schemaFile}): ${check.errors.join('; ')}`);
  }
  return {
    content: [{ type: 'text', text: JSON.stringify(payload, null, 2) }],
    structured: payload,
  };
}
