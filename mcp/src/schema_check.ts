// SPDX-License-Identifier: MIT
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const SCHEMAS_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '../../schemas');

export interface SchemaNode {
  readonly $ref?: string;
  readonly type?: string | readonly string[];
  readonly required?: readonly string[];
  readonly properties?: Record<string, SchemaNode>;
  readonly items?: SchemaNode;
  readonly minItems?: number;
  readonly maxItems?: number;
  readonly enum?: readonly unknown[];
  readonly minimum?: number;
  readonly maximum?: number;
  readonly additionalProperties?: boolean;
}

export function loadSchema(filename: string): SchemaNode {
  const raw = readFileSync(resolve(SCHEMAS_DIR, filename), 'utf8');
  return JSON.parse(raw) as SchemaNode;
}

function checkNode(val: unknown, node: SchemaNode, path: string, errors: string[]): void {
  if (node.$ref) {
    checkNode(val, loadSchema(node.$ref), path, errors);
    return;
  }
  if (node.enum && !node.enum.includes(val)) {
    errors.push(`${path}: value ${String(val)} not in enum [${node.enum.join(', ')}]`);
  }
  const types = Array.isArray(node.type) ? node.type : node.type ? [node.type] : [];
  if (val === null && types.includes('null')) return;
  const effType = types.find((t) => t !== 'null');
  if (effType === 'integer') {
    if (typeof val !== 'number' || !Number.isInteger(val)) {
      errors.push(`${path}: expected integer`);
      return;
    }
  } else if (effType === 'number') {
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      errors.push(`${path}: expected finite number`);
      return;
    }
  } else if (effType === 'boolean' && typeof val !== 'boolean') {
    errors.push(`${path}: expected boolean`);
    return;
  } else if (effType === 'string' && typeof val !== 'string') {
    errors.push(`${path}: expected string`);
    return;
  } else if (effType === 'array') {
    if (!Array.isArray(val)) {
      errors.push(`${path}: expected array`);
      return;
    }
    if (typeof node.minItems === 'number' && val.length < node.minItems) {
      errors.push(`${path}: length ${val.length} < minItems ${node.minItems}`);
    }
    if (typeof node.maxItems === 'number' && val.length > node.maxItems) {
      errors.push(`${path}: length ${val.length} > maxItems ${node.maxItems}`);
    }
    if (node.items) {
      val.forEach((item, idx) => checkNode(item, node.items!, `${path}[${idx}]`, errors));
    }
    return;
  } else if (effType === 'object') {
    if (typeof val !== 'object' || val === null || Array.isArray(val)) {
      errors.push(`${path}: expected object`);
      return;
    }
    const obj = val as Record<string, unknown>;
    const props = node.properties ?? {};
    for (const reqKey of node.required ?? []) {
      if (!Object.hasOwn(obj, reqKey)) errors.push(`${path}: missing required field '${reqKey}'`);
    }
    if (node.additionalProperties === false) {
      for (const k of Object.keys(obj)) {
        if (!Object.hasOwn(props, k)) errors.push(`${path}: unexpected additional property '${k}'`);
      }
    }
    for (const [k, spec] of Object.entries(props)) {
      if (Object.hasOwn(obj, k)) checkNode(obj[k], spec, `${path}.${k}`, errors);
    }
    return;
  }
  if (typeof node.minimum === 'number' && typeof val === 'number' && val < node.minimum) {
    errors.push(`${path}: ${val} < minimum ${node.minimum}`);
  }
  if (typeof node.maximum === 'number' && typeof val === 'number' && val > node.maximum) {
    errors.push(`${path}: ${val} > maximum ${node.maximum}`);
  }
}

export function validateAgainstSchemaNode(
  payload: unknown,
  schema: SchemaNode,
  label = 'root',
): { readonly ok: boolean; readonly errors: readonly string[] } {
  const errors: string[] = [];
  checkNode(payload, schema, label, errors);
  return { ok: errors.length === 0, errors };
}

export function validateAgainstSsotSchema(
  payload: Record<string, unknown>,
  schemaFilename: string,
): { readonly ok: boolean; readonly errors: readonly string[] } {
  return validateAgainstSchemaNode(payload, loadSchema(schemaFilename), schemaFilename);
}
