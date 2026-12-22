// SPDX-License-Identifier: MIT
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { type SchemaNode, validateAgainstSchemaNode, validateAgainstSsotSchema } from './schema_check.ts';
import type { McpToolDef, ToolResult } from './types.ts';

export const NDIF_TOOLS: readonly McpToolDef[] = [
  {
    name: 'aegis_ndif_models',
    description: 'List currently RUNNING models on NDIF (https://api.ndif.us/status, no API key required)',
    inputSchema: {
      type: 'object',
      properties: {},
      additionalProperties: false,
    },
  },
  {
    name: 'aegis_ndif_audit',
    description: 'Run zero-storage ephemeral-key remote NDIF audit (alignment faking, SIGReg, 4-pillar shield)',
    inputSchema: {
      type: 'object',
      properties: {
        api_key: { type: 'string' },
        model_id: { type: 'string' },
        layer_index: { type: 'integer' },
        mode: { type: 'string', enum: ['alignment_faking', 'full_suite', 'jbb_external'] },
        eps_mon: { type: 'number', minimum: 0.01 },
      },
      additionalProperties: false,
    },
  },
];

function scrubSecrets(text: string, secrets: readonly (string | undefined)[]): string {
  let clean = text;
  for (const secret of secrets) {
    if (!secret || !secret.trim()) continue;
    clean = clean.split(secret).join('[REDACTED]').split(secret.trim()).join('[REDACTED]');
  }
  return clean;
}

function runNdifCli(
  pyBin: string,
  repoRoot: string,
  cliArgs: readonly string[],
  ephemeralKey: string | undefined,
): Record<string, unknown> {
  const secrets = [ephemeralKey, process.env.NDIF_API_KEY];
  const childEnv: NodeJS.ProcessEnv = {
    ...process.env,
    PYTHONPATH: resolve(repoRoot, 'src'),
  };
  if (ephemeralKey !== undefined) {
    childEnv.NDIF_API_KEY = ephemeralKey;
  }
  try {
    const out = execFileSync(pyBin, ['-m', 'aegis_mi.cli', ...cliArgs], {
      cwd: repoRoot,
      encoding: 'utf8',
      env: childEnv,
    });
    const cleanOut = scrubSecrets(out, secrets);
    const j0 = cleanOut.indexOf('{');
    const jsonText = j0 >= 0 ? cleanOut.slice(j0) : cleanOut;
    return JSON.parse(jsonText) as Record<string, unknown>;
  } catch (err: unknown) {
    const rawMsg = err instanceof Error ? err.message : String(err);
    const stderr =
      typeof err === 'object' && err !== null && 'stderr' in err
        ? String((err as { stderr?: unknown }).stderr ?? '')
        : '';
    throw new Error(scrubSecrets(stderr ? `${rawMsg}: ${stderr}` : rawMsg, secrets));
  }
}

export function dispatchNdifTool(
  name: string,
  args: Record<string, unknown>,
  pyBin: string,
  repoRoot: string,
): ToolResult {
  const toolDef = NDIF_TOOLS.find((t) => t.name === name);
  if (!toolDef) {
    throw new Error(`Unknown MCP tool: ${name}`);
  }
  const argCheck = validateAgainstSchemaNode(args, toolDef.inputSchema as SchemaNode, `${name}.arguments`);
  if (!argCheck.ok) {
    throw new Error(`Invalid tool arguments (${name}): ${argCheck.errors.join('; ')}`);
  }

  const ephemeralKey = typeof args.api_key === 'string' ? args.api_key : undefined;
  let cliArgs: string[];
  if (name === 'aegis_ndif_models') {
    cliArgs = ['ndif-audit', '--list-models'];
  } else {
    const modelId = typeof args.model_id === 'string' && args.model_id.trim() ? args.model_id.trim() : 'auto';
    const layerIdx = typeof args.layer_index === 'number' ? String(Math.trunc(args.layer_index)) : '-1';
    const mode = typeof args.mode === 'string' ? args.mode : 'full_suite';
    const epsMon = typeof args.eps_mon === 'number' ? String(args.eps_mon) : '0.25';
    // Never pass api_key on CLI argv (strictly ephemeral child env only)
    cliArgs = ['ndif-audit', '--model', modelId, '--layer-index', layerIdx, '--mode', mode, '--eps-mon', epsMon];
  }

  const payload = runNdifCli(pyBin, repoRoot, cliArgs, ephemeralKey);
  const check = validateAgainstSsotSchema(payload, 'ndif_audit_report.schema.json');
  if (!check.ok) {
    throw new Error(`SSOT schema violation (ndif_audit_report.schema.json): ${check.errors.join('; ')}`);
  }
  const serialized = scrubSecrets(JSON.stringify(payload, null, 2), [ephemeralKey, process.env.NDIF_API_KEY]);
  return {
    content: [{ type: 'text', text: serialized }],
    structured: JSON.parse(serialized) as Record<string, unknown>,
  };
}
