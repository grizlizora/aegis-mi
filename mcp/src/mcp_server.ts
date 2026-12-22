// SPDX-License-Identifier: MIT
import { createServer, type Server } from 'node:http';
import { createInterface } from 'node:readline';
import { dispatchTool, MCP_TOOLS, NDIF_TOOLS } from './tools.ts';
import type { JsonRpcRequest, JsonRpcResponse } from './types.ts';

const MAX_BODY_BYTES = 1_048_576;

export interface McpServerOptions {
  readonly ndifOnly?: boolean;
}

export function handleJsonRpc(req: unknown, opts: McpServerOptions = {}): JsonRpcResponse | null {
  if (req === null || typeof req !== 'object' || Array.isArray(req)) {
    return { jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request: expected JSON object' } };
  }
  const typed = req as Record<string, unknown>;
  if (typed.jsonrpc !== '2.0' || typeof typed.method !== 'string') {
    const id = Object.hasOwn(typed, 'id') ? (typed.id as string | number | null) : null;
    return { jsonrpc: '2.0', id, error: { code: -32600, message: 'Invalid Request: jsonrpc 2.0 and method required' } };
  }
  if (!Object.hasOwn(typed, 'id') || typed.method.startsWith('notifications/')) {
    return null;
  }
  const rpc = typed as unknown as JsonRpcRequest;
  const id = rpc.id ?? null;
  const activeTools = opts.ndifOnly ? NDIF_TOOLS : MCP_TOOLS;
  try {
    if (rpc.method === 'initialize') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: '2024-11-05',
          serverInfo: { name: opts.ndifOnly ? 'aegis-mi-ndif-mcp' : 'aegis-mi-mcp', version: '0.1.0' },
          capabilities: { tools: {} },
        },
      };
    }
    if (rpc.method === 'tools/list') {
      return { jsonrpc: '2.0', id, result: { tools: activeTools } };
    }
    if (rpc.method === 'tools/call') {
      const p = rpc.params as unknown;
      if (p === null || typeof p !== 'object' || Array.isArray(p) || typeof (p as Record<string, unknown>).name !== 'string') {
        return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid params: expected { name: string, arguments?: object }' } };
      }
      const pObj = p as Record<string, unknown>;
      const rawArgs = Object.hasOwn(pObj, 'arguments') && pObj.arguments !== undefined ? pObj.arguments : {};
      if (rawArgs === null || typeof rawArgs !== 'object' || Array.isArray(rawArgs)) {
        return { jsonrpc: '2.0', id, error: { code: -32602, message: 'Invalid params: arguments must be object' } };
      }
      const res = dispatchTool(pObj.name as string, rawArgs as Record<string, unknown>, activeTools);
      return { jsonrpc: '2.0', id, result: { content: res.content } };
    }
    return { jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${rpc.method}` } };
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    const code = msg.startsWith('Invalid tool arguments') || msg.startsWith('Unknown MCP tool') ? -32602 : -32000;
    return { jsonrpc: '2.0', id, error: { code, message: msg } };
  }
}

export function parseAndHandleJsonRpc(raw: string, opts: McpServerOptions = {}): JsonRpcResponse | null {
  let req: unknown;
  try {
    req = JSON.parse(raw);
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    return { jsonrpc: '2.0', id: null, error: { code: -32700, message: `Parse error: ${msg}` } };
  }
  return handleJsonRpc(req, opts);
}

export function startStdioMcpServer(opts: McpServerOptions = {}): void {
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on('line', (line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    const resp = parseAndHandleJsonRpc(trimmed, opts);
    if (resp !== null) process.stdout.write(`${JSON.stringify(resp)}\n`);
  });
}

export function startStreamableHttpMcpServer(host = '127.0.0.1', port = 8788, opts: McpServerOptions = {}): Server {
  const srv = createServer((req, res) => {
    const cleanUrl = (req.url ?? '').split('?', 1)[0];
    if (req.method !== 'POST' || cleanUrl !== '/mcp') {
      res.writeHead(404, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'Use POST /mcp' }));
      return;
    }
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    let tooLarge = false;
    req.on('data', (c: Buffer) => {
      totalBytes += c.length;
      if (totalBytes > MAX_BODY_BYTES) {
        if (!tooLarge) {
          tooLarge = true;
          res.writeHead(413, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'Payload Too Large' }));
        }
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => {
      if (tooLarge) return;
      const resp = parseAndHandleJsonRpc(Buffer.concat(chunks).toString('utf8'), opts);
      if (resp === null) {
        res.writeHead(202);
        res.end();
        return;
      }
      const status = resp.error?.code === -32700 || resp.error?.code === -32600 ? 400 : 200;
      res.writeHead(status, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(resp));
    });
  });
  srv.listen(port, host);
  return srv;
}
