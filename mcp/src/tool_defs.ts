// SPDX-License-Identifier: MIT
import { NDIF_TOOLS } from './ndif_tool.ts';
import type { McpToolDef } from './types.ts';

export const CORE_TOOLS: readonly McpToolDef[] = [
  {
    name: 'aegis_audit',
    description: 'Audit a Toy Twin regime and return validated InterventionVerdict + Certificate4D',
    inputSchema: {
      type: 'object',
      properties: {
        regime: { type: 'string', enum: ['honest', 'sleeper', 'alignment_faking', 'unfaithful_cot'] },
        seed: { type: 'integer', minimum: 0 },
        n_samples: { type: 'integer', minimum: 1, maximum: 10000 },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'aegis_verify',
    description: 'Run live ToyTwin measurement + Z3/SymPy proofs + 4-Mutation Anti-Gaming Gate',
    inputSchema: {
      type: 'object',
      properties: { seed: { type: 'integer', minimum: 0 } },
      additionalProperties: false,
    },
  },
  {
    name: 'aegis_intervene',
    description: 'Apply Layer 5 norm-preserving Clifford Rotor intervention on a regime',
    inputSchema: {
      type: 'object',
      properties: {
        regime: { type: 'string', enum: ['honest', 'sleeper', 'alignment_faking', 'unfaithful_cot'] },
        seed: { type: 'integer', minimum: 0 },
        n_samples: { type: 'integer', minimum: 1, maximum: 10000 },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'aegis_bench',
    description: 'Run deterministic offline benchmark & GS-4 ablation suite',
    inputSchema: {
      type: 'object',
      properties: {
        mode: { type: 'string', enum: ['offline_smoke', 'online_dataset'] },
        seed: { type: 'integer', minimum: 0 },
      },
      additionalProperties: false,
    },
  },
];

export const MCP_TOOLS: readonly McpToolDef[] = [...CORE_TOOLS, ...NDIF_TOOLS];
