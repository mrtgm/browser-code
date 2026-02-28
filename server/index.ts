import http from 'node:http';
import https from 'node:https';

const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;
const VERTEX_PROJECT_ID = process.env.ANTHROPIC_VERTEX_PROJECT_ID || process.env.GOOGLE_CLOUD_PROJECT;
const VERTEX_REGION = process.env.CLOUD_ML_REGION || 'us-east5';
const PORT = parseInt(process.env.PORT || '3456', 10);
const ANTHROPIC_HOST = 'api.anthropic.com';

type Mode = 'api-key' | 'vertex';
let mode: Mode;

if (ANTHROPIC_API_KEY) {
  mode = 'api-key';
} else if (VERTEX_PROJECT_ID) {
  mode = 'vertex';
} else {
  console.error('Error: No authentication method available.');
  console.error('');
  console.error('Option 1 — Vertex AI (recommended if you use Claude Code):');
  console.error('  export ANTHROPIC_VERTEX_PROJECT_ID=your-project-id');
  console.error('  export CLOUD_ML_REGION=us-east5');
  console.error('  Then run: gcloud auth application-default login');
  console.error('');
  console.error('Option 2 — API Key:');
  console.error('  export ANTHROPIC_API_KEY=sk-ant-...');
  process.exit(1);
}

// Vertex AI: dynamically import the SDK and create client
let vertexClient: any = null;

async function initVertexClient(): Promise<void> {
  if (mode !== 'vertex') return;
  const { default: AnthropicVertex } = await import('@anthropic-ai/vertex-sdk');
  vertexClient = new AnthropicVertex({
    projectId: VERTEX_PROJECT_ID,
    region: VERTEX_REGION,
  });
}

// Handle requests using direct API key proxy
function handleApiKeyProxy(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  body: Buffer
): void {
  const proxyReq = https.request(
    {
      hostname: ANTHROPIC_HOST,
      port: 443,
      path: req.url,
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-api-key': ANTHROPIC_API_KEY!,
        'anthropic-version': (req.headers['anthropic-version'] as string) || '2023-06-01',
        ...(req.headers['anthropic-beta']
          ? { 'anthropic-beta': req.headers['anthropic-beta'] as string }
          : {}),
      },
    },
    (proxyRes) => {
      const headers: Record<string, string | string[]> = {
        'Access-Control-Allow-Origin': '*',
      };
      for (const [key, value] of Object.entries(proxyRes.headers)) {
        if (value !== undefined) {
          headers[key] = value as string | string[];
        }
      }
      res.writeHead(proxyRes.statusCode || 500, headers);
      proxyRes.pipe(res);
    }
  );

  proxyReq.on('error', (err) => {
    console.error('Proxy request error:', err.message);
    res.writeHead(502, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: `Proxy error: ${err.message}` }));
  });

  proxyReq.write(body);
  proxyReq.end();
}

/**
 * Convert Anthropic API model names to Vertex AI format.
 * Anthropic API: claude-sonnet-4-20250514 (hyphens throughout)
 * Vertex AI:     claude-sonnet-4@20250514 (@ before date suffix)
 */
function toVertexModelName(model: string): string {
  // Match pattern: name-YYYYMMDD at end of string
  const match = model.match(/^(.+)-(\d{8})$/);
  if (match) {
    return `${match[1]}@${match[2]}`;
  }
  return model;
}

// Handle requests using Vertex AI SDK
async function handleVertexRequest(
  res: http.ServerResponse,
  body: Buffer
): Promise<void> {
  try {
    const params = JSON.parse(body.toString());
    params.model = toVertexModelName(params.model);
    const isStreaming = params.stream === true;

    if (isStreaming) {
      const stream = await vertexClient.messages.create({ ...params, stream: true });

      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'Connection': 'keep-alive',
        'Access-Control-Allow-Origin': '*',
      });

      for await (const event of stream) {
        res.write(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);
      }
      res.end();
    } else {
      const response = await vertexClient.messages.create(params);
      res.writeHead(200, {
        'Content-Type': 'application/json',
        'Access-Control-Allow-Origin': '*',
      });
      res.end(JSON.stringify(response));
    }
  } catch (err: any) {
    console.error('Vertex AI request error:', err.message);
    const status = err.status || 500;
    res.writeHead(status, {
      'Content-Type': 'application/json',
      'Access-Control-Allow-Origin': '*',
    });
    res.end(JSON.stringify({
      type: 'error',
      error: { type: 'api_error', message: err.message },
    }));
  }
}

const server = http.createServer((req, res) => {
  // CORS headers
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader(
    'Access-Control-Allow-Headers',
    'Content-Type, x-api-key, anthropic-version, anthropic-dangerous-direct-browser-access, anthropic-beta'
  );
  res.setHeader('Access-Control-Expose-Headers', '*');

  if (req.method === 'OPTIONS') {
    res.writeHead(204);
    res.end();
    return;
  }

  if (req.method !== 'POST' || !req.url?.startsWith('/v1/messages')) {
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: 'Not found. Only POST /v1/messages is supported.' }));
    return;
  }

  const chunks: Buffer[] = [];
  req.on('data', (chunk: Buffer) => chunks.push(chunk));
  req.on('end', () => {
    const body = Buffer.concat(chunks);

    if (mode === 'api-key') {
      handleApiKeyProxy(req, res, body);
    } else {
      handleVertexRequest(res, body);
    }
  });
});

async function main(): Promise<void> {
  await initVertexClient();

  server.listen(PORT, () => {
    console.log(`Local proxy server running at http://localhost:${PORT}`);
    if (mode === 'api-key') {
      console.log('Mode: API Key (direct proxy to api.anthropic.com)');
    } else {
      console.log(`Mode: Vertex AI (project: ${VERTEX_PROJECT_ID}, region: ${VERTEX_REGION})`);
    }
    console.log('The extension can now connect in "Local Server" mode.');
  });
}

main().catch((err) => {
  console.error('Failed to start server:', err.message);
  process.exit(1);
});
