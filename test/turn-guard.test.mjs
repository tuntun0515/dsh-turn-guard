import test from 'node:test';
import assert from 'node:assert/strict';
import { apply, normalizeImageTarget, parseRetryAtMs, resolveConfig } from '../src/index.js';
import { normalizeToolParameters, sanitizeTools } from '../src/schema.js';

const stopChunk = { type: 'finish', reason: { kind: 'stop' } };
const okAnswer = text => [{ type: 'text-delta', text }, stopChunk];
const errorAnswer = failure => [{ type: 'finish', reason: { kind: 'error', failure } }];

function createHarness({ routes = {}, models = {}, tools = [], attachments, resolveModelInfo, agents } = {}) {
  const handlers = new Map();
  const disposers = [];
  const calls = [];
  const routeCounts = new Map();
  const logs = [];
  const toolList = [...tools];

  function on(event, handler) {
    const list = handlers.get(event) ?? [];
    list.push(handler);
    handlers.set(event, list);
    return () => {
      const current = handlers.get(event) ?? [];
      const index = current.indexOf(handler);
      if (index >= 0) current.splice(index, 1);
    };
  }

  function effect(fn) {
    const disposer = fn();
    if (typeof disposer === 'function') disposers.push(disposer);
    return disposer;
  }

  async function* routeStream(options) {
    const key = `${options.provider}/${options.model}`;
    calls.push({ key, options });
    const count = (routeCounts.get(key) ?? 0) + 1;
    routeCounts.set(key, count);
    const behavior = routes[key];
    if (behavior === undefined) {
      yield { type: 'finish', reason: { kind: 'error', failure: { message: `no adapter registered for provider "${options.provider}"`, code: 'NO_ADAPTER' } } };
      return;
    }
    let result = typeof behavior === 'function' ? behavior(options, count) : behavior;
    if (result && typeof result.then === 'function') result = await result;
    if (result && typeof result[Symbol.asyncIterator] === 'function') {
      yield* result;
      return;
    }
    for (const chunk of result ?? []) yield chunk;
  }

  function runWaterfall(options) {
    const list = handlers.get('llm/stream') ?? [];
    const invoke = index => (index >= list.length ? routeStream(options) : list[index](options, () => invoke(index + 1)));
    return invoke(0);
  }

  const llm = {
    listProviders: () => Object.keys(models).map(id => ({ id, name: id })),
    listModels: async (provider) => models[provider] ?? [],
    resolveModelInfo: async (provider, model) => {
      if (resolveModelInfo) {
        const result = await resolveModelInfo(provider, model);
        if (result !== undefined) return result;
      }
      return { provider, id: model, name: model };
    },
    stream: options => runWaterfall(options),
  };

  const services = {
    tools: {
      getAll: () => toolList,
      register: (tool) => { toolList.push(tool); return () => {}; },
    },
    attachments,
    agents,
  };

  const ctx = {
    logger: {
      info: (...args) => logs.push(args.join(' ')),
      warn: (...args) => logs.push(args.join(' ')),
    },
    effect,
    on,
    inject(deps, callback) {
      if (!deps.every(name => services[name] !== undefined)) return;
      const scoped = {
        ...ctx,
        effect,
        on,
        get: name => services[name],
      };
      for (const name of deps) scoped[name] = services[name];
      callback(scoped);
    },
    get: name => services[name],
    llm,
  };

  return { ctx, llm, handlers, calls, routeCounts, toolList, logs, dispose: () => { for (const d of disposers.reverse()) d(); } };
}

async function collect(iterable) {
  const chunks = [];
  for await (const chunk of iterable) chunks.push(chunk);
  return chunks;
}

const testConfig = {
  writeStatus: false,
  retryInitialDelayMs: 1,
  retryMaxDelayMs: 4,
  stepRetryInitialDelayMs: 1,
  stepRetryMaxDelayMs: 2,
  catalogTimeoutMs: 200,
};

const userOptions = (extra = {}) => ({
  provider: 'p',
  model: 'm',
  messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }],
  ...extra,
});

const selectionAgent = () => {
  const selections = [];
  return { selections, model: { select(selection) { selections.push(selection); } } };
};

test('author-DSL tool parameters are compiled to JSON Schema', () => {
  const raw = {
    kind: { type: 'string', enum: ['note', 'wiki'], required: true, description: 'Note or wiki page.' },
    title: { type: 'string', required: true, description: 'Short subject line.' },
    limit: { type: 'integer', description: 'Maximum entries.' },
  };
  const normalized = normalizeToolParameters(raw);
  assert.deepEqual(normalized, {
    type: 'object',
    properties: {
      kind: { type: 'string', enum: ['note', 'wiki'], description: 'Note or wiki page.' },
      title: { type: 'string', description: 'Short subject line.' },
      limit: { type: 'integer', description: 'Maximum entries.' },
    },
    required: ['kind', 'title'],
  });
  const compiled = JSON.stringify(normalized);
  assert.ok(!compiled.includes('"required":true'));
});

test('already-valid JSON Schema is returned by reference', () => {
  const standard = {
    type: 'object',
    properties: { a: { type: 'string' }, b: { type: 'integer' } },
    required: ['a'],
    additionalProperties: false,
  };
  assert.equal(normalizeToolParameters(standard), standard);
  assert.equal(sanitizeTools([{ name: 'x', description: 'd', parameters: standard }]), null);
});

test('nested legacy required markers are hoisted into the parent required array', () => {
  const nested = {
    type: 'object',
    properties: {
      inner: {
        type: 'object',
        properties: { x: { type: 'string', required: true }, y: { type: 'number' } },
        additionalProperties: false,
      },
      jsonField: { type: 'json', required: true },
    },
    required: ['inner'],
  };
  const normalized = normalizeToolParameters(nested);
  assert.deepEqual(normalized.required, ['inner', 'jsonField']);
  assert.deepEqual(normalized.properties.inner.required, ['x']);
  assert.equal(normalized.properties.jsonField.type, undefined);
  assert.equal(JSON.stringify(nested).includes('"required":true'), true);
  assert.equal(JSON.stringify(normalized).includes('"required":true'), false);
});

test('sanitizeTools returns a new array only when a tool changed', () => {
  const raw = { title: { type: 'string', required: true } };
  const tools = [
    { name: 'memory_write', description: 'd', parameters: raw },
    { name: 'ok', description: 'ok', parameters: { type: 'object', properties: {} } },
  ];
  const sanitized = sanitizeTools(tools);
  assert.notEqual(sanitized, tools);
  assert.equal(sanitized[1], tools[1]);
  assert.equal(sanitized[0].parameters.type, 'object');
  assert.deepEqual(sanitized[0].parameters.required, ['title']);
  assert.equal(sanitized[0].parameters.properties.title.required, undefined);
});

test('parseRetryAtMs reads local unlock timestamps from provider messages', () => {
  const now = new Date(2026, 11, 15, 21, 0, 0).getTime();
  const message = 'CodeBuddy (腾讯)：模型 deepseek-v4.1-flash 的可用账号均在限流中，最近一个将于 2026/12/16 00:00:00 解禁。';
  assert.equal(parseRetryAtMs(message, now), new Date(2026, 11, 16, 0, 0, 0).getTime());
  assert.equal(parseRetryAtMs('最近一个将于 2026/12/3 00:00:00 解禁', now), undefined);
});

test('normalizeImageTarget upgrades legacy {maxBytes} budgets', () => {
  const ref = { width: 326, height: 33, bytes: 4067 };
  const legacy = { width: 326, height: 33, maxBytes: 1048576 };
  const normalized = normalizeImageTarget(ref, legacy, 50 * 1024 * 1024);
  assert.equal(normalized.maxImageBytes, 1048576);
  assert.equal(normalized.imageTargetBytes, 1048576);
  assert.equal(normalized.width, 326);
  assert.equal(normalized.height, 33);
  // already-valid target keeps identity
  const valid = { width: 100, height: 50, maxImageBytes: 2048, imageTargetBytes: 1024 };
  assert.equal(normalizeImageTarget(ref, valid, 50 * 1024 * 1024), valid);
  // totally missing fields fall back to the stored image size
  const bare = normalizeImageTarget(ref, undefined, 50 * 1024 * 1024);
  assert.equal(bare.maxImageBytes, 4067);
  assert.equal(bare.imageTargetBytes, 4067);
});

test('transient failures retry on the same route and then succeed', async () => {
  const h = createHarness({
    routes: {
      'p/m': (_options, n) => (n < 3 ? errorAnswer({ message: '502 bad gateway', code: 'SERVER', status: 502 }) : okAnswer('recovered')),
    },
    models: { p: [{ provider: 'p', id: 'm', name: 'm' }] },
  });
  apply(h.ctx, { ...testConfig, maxTransientRetries: 2, failover: false });
  const chunks = await collect(h.llm.stream(userOptions()));
  assert.deepEqual(chunks.at(-1), stopChunk);
  assert.equal(chunks.find(chunk => chunk.type === 'text-delta')?.text, 'recovered');
  assert.equal(h.routeCounts.get('p/m'), 3);
  h.dispose();
});

test('quota failure fails over to a healthy route and switches future selection', async () => {
  const agent = selectionAgent();
  const h = createHarness({
    routes: {
      'buddy/deepseek-v4.1-flash': () => errorAnswer({
        message: 'CodeBuddy (腾讯)：模型 deepseek-v4.1-flash 的可用账号均在限流中，最近一个将于 2026/12/16 00:00:00 解禁。',
        code: 'QUOTA_EXCEEDED',
      }),
      'codearts/deepseek-v4.1-flash': () => okAnswer('from codearts'),
    },
    models: {
      buddy: [
        { provider: 'buddy', id: 'deepseek-v4.1-flash', name: 'deepseek-v4.1-flash', inputModalities: ['text'] },
        { provider: 'buddy', id: 'hy4-preview', name: 'hy4-preview', inputModalities: ['text'] },
      ],
      codearts: [
        { provider: 'codearts', id: 'other-model', name: 'other', inputModalities: ['text'] },
        { provider: 'codearts', id: 'deepseek-v4.1-flash', name: 'deepseek-v4.1-flash', inputModalities: ['text'] },
      ],
    },
    agents: { get: id => (id === 'sess-1' ? agent : undefined) },
  });
  apply(h.ctx, { ...testConfig, maxFailoverAttempts: 3 });
  const chunks = await collect(h.llm.stream(userOptions({
    provider: 'buddy',
    model: 'deepseek-v4.1-flash',
    sessionId: 'sess-1',
  })));
  assert.equal(chunks.find(chunk => chunk.type === 'text-delta')?.text, 'from codearts');
  assert.deepEqual(chunks.at(-1), stopChunk);
  assert.equal(h.routeCounts.get('buddy/deepseek-v4.1-flash'), 1);
  assert.equal(h.routeCounts.get('codearts/deepseek-v4.1-flash'), 1);
  assert.deepEqual(agent.selections, [{ provider: 'codearts', model: 'deepseek-v4.1-flash' }]);

  // Next call skips the cooling-down primary entirely.
  const second = await collect(h.llm.stream(userOptions({
    provider: 'buddy',
    model: 'deepseek-v4.1-flash',
    sessionId: 'sess-1',
  })));
  assert.equal(second.find(chunk => chunk.type === 'text-delta')?.text, 'from codearts');
  assert.equal(h.routeCounts.get('buddy/deepseek-v4.1-flash'), 1);
  h.dispose();
});

test('compaction-purpose calls fail over without switching the conversation model', async () => {
  const agent = selectionAgent();
  const h = createHarness({
    routes: {
      'buddy/deepseek-v4.1-flash': () => errorAnswer({ message: '所有账号均受限', code: 'QUOTA_EXCEEDED' }),
      'codearts/deepseek-v4.1-flash': () => okAnswer('summary'),
    },
    models: {
      buddy: [{ provider: 'buddy', id: 'deepseek-v4.1-flash', name: 'deepseek-v4.1-flash' }],
      codearts: [{ provider: 'codearts', id: 'deepseek-v4.1-flash', name: 'deepseek-v4.1-flash' }],
    },
    agents: { get: () => agent },
  });
  apply(h.ctx, { ...testConfig });
  const chunks = await collect(h.llm.stream(userOptions({
    provider: 'buddy',
    model: 'deepseek-v4.1-flash',
    sessionId: 'sess-1',
    purpose: 'compaction',
  })));
  assert.equal(chunks.find(chunk => chunk.type === 'text-delta')?.text, 'summary');
  assert.equal(agent.selections.length, 0);
  h.dispose();
});

test('a failure after partial content passes through without failover', async () => {
  const agent = selectionAgent();
  const h = createHarness({
    routes: {
      'p/m': () => [
        { type: 'text-delta', text: 'partial' },
        { type: 'finish', reason: { kind: 'error', failure: { message: 'stream closed', code: 'STREAM_CLOSED' } } },
      ],
      'q/n': () => okAnswer('should not be used'),
    },
    models: {
      p: [{ provider: 'p', id: 'm', name: 'm' }],
      q: [{ provider: 'q', id: 'n', name: 'n' }],
    },
    agents: { get: () => agent },
  });
  apply(h.ctx, { ...testConfig });
  const chunks = await collect(h.llm.stream(userOptions({ sessionId: 's' })));
  assert.deepEqual(chunks.map(chunk => chunk.type), ['text-delta', 'finish']);
  assert.equal(chunks[1].reason.kind, 'error');
  assert.equal(chunks[1].reason.failure.code, 'STREAM_CLOSED');
  assert.equal(h.routeCounts.get('p/m'), 1);
  assert.equal(h.routeCounts.get('q/n'), undefined);
  assert.equal(agent.selections.length, 0);
  h.dispose();
});

test('when every route fails the original primary failure is returned', async () => {
  const h = createHarness({
    routes: {
      'p/m': () => errorAnswer({ message: '502 primary', code: 'SERVER', status: 502 }),
      'q/n': () => errorAnswer({ message: '503 fallback', code: 'SERVER', status: 503 }),
    },
    models: {
      p: [{ provider: 'p', id: 'm', name: 'm' }],
      q: [{ provider: 'q', id: 'n', name: 'n' }],
    },
  });
  apply(h.ctx, { ...testConfig, maxTransientRetries: 1 });
  const chunks = await collect(h.llm.stream(userOptions()));
  const finish = chunks.at(-1);
  assert.equal(finish.type, 'finish');
  assert.equal(finish.reason.kind, 'error');
  assert.equal(finish.reason.failure.code, 'SERVER');
  assert.match(finish.reason.failure.message, /502 primary/);
  assert.equal(h.routeCounts.get('p/m'), 2);
  assert.equal(h.routeCounts.get('q/n'), 1);
  h.dispose();
});

test('terminal failures keep the image-offload count and request id for the offload executor', async () => {
  const h = createHarness({
    routes: {
      'p/m': () => errorAnswer({
        message: 'pi-ai request images exceed the 20971520-byte base64 bound; 41 more oldest occurrence(s) must be offloaded.',
        code: 'IMAGE_OFFLOAD_REQUIRED',
        offloadImages: 41,
        requestId: 'req-image-1',
      }),
    },
    models: { p: [{ provider: 'p', id: 'm', name: 'm' }] },
  });
  apply(h.ctx, { ...testConfig, failover: false });
  const chunks = await collect(h.llm.stream(userOptions()));
  const finish = chunks.at(-1);
  assert.equal(finish.type, 'finish');
  assert.equal(finish.reason.kind, 'error');
  assert.equal(finish.reason.failure.code, 'IMAGE_OFFLOAD_REQUIRED');
  assert.equal(finish.reason.failure.offloadImages, 41);
  assert.equal(finish.reason.failure.requestId, 'req-image-1');
  assert.equal(h.routeCounts.get('p/m'), 1);
  h.dispose();
});

test('IMAGE_OFFLOAD_REQUIRED is handed to the offload executor without cooling the route or failing over', async () => {
  const h = createHarness({
    routes: {
      'p/m': () => errorAnswer({
        message: 'pi-ai request images exceed the 20971520-byte base64 bound; 41 more oldest occurrence(s) must be offloaded.',
        code: 'IMAGE_OFFLOAD_REQUIRED',
        offloadImages: 41,
      }),
      'q/n': () => okAnswer('should not be called'),
    },
    models: {
      p: [{ provider: 'p', id: 'm', name: 'm', inputModalities: ['text', 'image'] }],
      q: [{ provider: 'q', id: 'n', name: 'n', inputModalities: ['text', 'image'] }],
    },
  });
  apply(h.ctx, { ...testConfig, maxTransientRetries: 2, failover: true });
  const chunks = await collect(h.llm.stream(userOptions()));
  const finish = chunks.at(-1);
  assert.equal(finish.type, 'finish');
  assert.equal(finish.reason.kind, 'error');
  assert.equal(finish.reason.failure.code, 'IMAGE_OFFLOAD_REQUIRED');
  assert.equal(finish.reason.failure.offloadImages, 41);
  assert.equal(h.routeCounts.get('p/m'), 1);
  assert.equal(h.routeCounts.get('q/n'), undefined);
  h.dispose();
});

test('abort during retry wait ends with an aborted finish promptly', async () => {
  const h = createHarness({
    routes: { 'p/m': () => errorAnswer({ message: 'timeout', code: 'TIMEOUT' }) },
    models: { p: [{ provider: 'p', id: 'm', name: 'm' }] },
  });
  apply(h.ctx, { ...testConfig, retryInitialDelayMs: 10000, retryMaxDelayMs: 10000, failover: false });
  const controller = new AbortController();
  setTimeout(() => controller.abort(), 20);
  const started = Date.now();
  const chunks = await collect(h.llm.stream(userOptions({ signal: controller.signal })));
  assert.ok(Date.now() - started < 1000);
  assert.equal(chunks.at(-1).reason.kind, 'aborted');
  assert.equal(h.routeCounts.get('p/m'), 1);
  h.dispose();
});

test('agent/request-error listener extends retries within its own budget', async () => {
  const h = createHarness({ routes: {} });
  apply(h.ctx, { ...testConfig, maxStepRecoveries: 2, maxRecoveryWindowMs: 60000 });
  const listener = h.handlers.get('agent/request-error')[0];
  const payload = {
    agent: { id: 'a' },
    turn: 1,
    step: 1,
    provider: 'p',
    failure: { message: '502', code: 'SERVER' },
    signal: new AbortController().signal,
  };
  assert.deepEqual(await listener(payload, async () => undefined), { kind: 'retry' });
  assert.deepEqual(await listener(payload, async () => undefined), { kind: 'retry' });
  assert.equal(await listener(payload, async () => undefined), undefined);
  // non-transient failures are never extended
  const other = { ...payload, step: 2, failure: { message: '账号均受限', code: 'QUOTA_EXCEEDED' } };
  assert.equal(await listener(other, async () => undefined), undefined);
  // a downstream retry decision wins
  assert.deepEqual(await listener({ ...payload, step: 3 }, async () => ({ kind: 'retry' })), { kind: 'retry' });
  h.dispose();
});

test('compatibility patches: image target, model context fallback, registry tool schemas', async () => {
  const captured = [];
  const attachments = {
    imageLimits: { maxImageBytes: 50 * 1024 * 1024 },
    async readImageRequest(ref, target) {
      captured.push({ ref, target });
      return { ref, target };
    },
  };
  const rawMemoryWrite = {
    name: 'memory_write',
    description: 'd',
    parameters: { title: { type: 'string', required: true } },
  };
  const h = createHarness({
    routes: {},
    models: { p: [{ provider: 'p', id: 'm', name: 'm' }] },
    attachments,
    tools: [rawMemoryWrite],
    resolveModelInfo: async (provider, model) => {
      if (provider === 'broken') throw new Error('adapter resolution exploded');
      return { provider, id: model, name: model }; // no context declared
    },
  });
  apply(h.ctx, { ...testConfig });
  // 1) image target normalized before hitting the store
  await attachments.readImageRequest({ width: 326, height: 33, bytes: 4067 }, { width: 326, height: 33, maxBytes: 1048576 });
  assert.equal(captured[0].target.maxImageBytes, 1048576);
  assert.equal(captured[0].target.imageTargetBytes, 1048576);
  // 2) model info gets a fallback context window, including when resolution throws
  const info = await h.llm.resolveModelInfo('p', 'm');
  assert.equal(info.context.contextWindow, 1000000);
  const broken = await h.llm.resolveModelInfo('broken', 'x');
  assert.equal(broken.context.contextWindow, 1000000);
  // 3) registry tool schema fixed in place; status tool registered with valid schema
  assert.equal(rawMemoryWrite.parameters.type, 'object');
  assert.deepEqual(rawMemoryWrite.parameters.required, ['title']);
  const statusTool = h.toolList.find(tool => tool.name === 'turn_guard_status');
  assert.ok(statusTool);
  assert.equal(statusTool.parameters.type, 'object');
  h.dispose();
});

test('wire-level tool sanitizer repairs tools registered after activation', async () => {
  const h = createHarness({
    routes: { 'p/m': () => okAnswer('fine') },
    models: { p: [{ provider: 'p', id: 'm', name: 'm' }] },
  });
  apply(h.ctx, { ...testConfig });
  const rawTool = { name: 'late_tool', description: 'd', parameters: { x: { type: 'string', required: true } } };
  const chunks = await collect(h.llm.stream(userOptions({ tools: [rawTool] })));
  assert.equal(chunks.at(-1).reason.kind, 'stop');
  const sent = h.calls[0].options.tools[0];
  assert.equal(sent.parameters.type, 'object');
  assert.deepEqual(sent.parameters.required, ['x']);
  // original request object was not mutated
  assert.equal(rawTool.parameters.type, undefined);
  h.dispose();
});

test('image requests only fail over to image-capable candidates', async () => {
  const h = createHarness({
    routes: {
      'p/m': () => errorAnswer({ message: '账号均受限', code: 'QUOTA_EXCEEDED' }),
      'textonly/model': () => okAnswer('text only'),
      'vision/vm': () => okAnswer('vision reply'),
    },
    models: {
      p: [{ provider: 'p', id: 'm', name: 'm', inputModalities: ['text', 'image'] }],
      textonly: [{ provider: 'textonly', id: 'model', name: 'model', inputModalities: ['text'] }],
      vision: [{ provider: 'vision', id: 'vm', name: 'vm', inputModalities: ['text', 'image'] }],
    },
  });
  apply(h.ctx, { ...testConfig });
  const chunks = await collect(h.llm.stream(userOptions({
    messages: [{
      role: 'user',
      content: [{ type: 'image', attachment: { attachmentId: 'sha256:x', mediaType: 'image/png', width: 10, height: 10, bytes: 100 } }, { type: 'text', text: 'see image' }],
    }],
  })));
  assert.equal(chunks.find(chunk => chunk.type === 'text-delta')?.text, 'vision reply');
  assert.equal(h.routeCounts.get('textonly/model'), undefined);
  assert.equal(h.routeCounts.get('vision/vm'), 1);
  h.dispose();
});

test('fallback request adapts reasoning effort and maxTokens to the candidate', async () => {
  const seen = [];
  const h = createHarness({
    routes: {
      'p/m': () => errorAnswer({ message: '余额不足', code: 'VIBEDEV_INSUFFICIENT_BALANCE' }),
      'q/n': (options) => {
        seen.push(options);
        return okAnswer('cheap');
      },
    },
    models: {
      p: [{ provider: 'p', id: 'm', name: 'm' }],
      q: [{ provider: 'q', id: 'n', name: 'n' }],
    },
    resolveModelInfo: async (provider, model) => {
      if (provider === 'q') return { provider, id: model, name: model, defaultMaxTokens: 4096 };
      return { provider, id: model, name: model };
    },
  });
  apply(h.ctx, { ...testConfig });
  const chunks = await collect(h.llm.stream(userOptions({
    reasoningEffort: 'high',
    maxTokens: 131072,
  })));
  assert.equal(chunks.find(chunk => chunk.type === 'text-delta')?.text, 'cheap');
  assert.equal(seen.length, 1);
  assert.equal(seen[0].provider, 'q');
  assert.equal(seen[0].reasoningEffort, undefined);
  assert.equal(seen[0].maxTokens, 4096);
  h.dispose();
});

test('explicit fallbackModels order wins over auto discovery', async () => {
  const h = createHarness({
    routes: {
      'p/m': () => errorAnswer({ message: 'quota', code: 'QUOTA' }),
      'z/model': () => okAnswer('explicit'),
      'a/model': () => okAnswer('auto'),
    },
    models: {
      p: [{ provider: 'p', id: 'm', name: 'm' }],
      a: [{ provider: 'a', id: 'model', name: 'model' }],
      z: [{ provider: 'z', id: 'model', name: 'model' }],
    },
  });
  apply(h.ctx, { ...testConfig, fallbackModels: ['z/model'] });
  const chunks = await collect(h.llm.stream(userOptions()));
  assert.equal(chunks.find(chunk => chunk.type === 'text-delta')?.text, 'explicit');
  assert.equal(h.routeCounts.get('z/model'), 1);
  assert.equal(h.routeCounts.get('a/model'), undefined);
  h.dispose();
});

test('disabled providers are never selected automatically', async () => {
  const h = createHarness({
    routes: {
      'p/m': () => errorAnswer({ message: 'quota', code: 'QUOTA' }),
      'bad/model': () => okAnswer('bad'),
      'good/model': () => okAnswer('good'),
    },
    models: {
      p: [{ provider: 'p', id: 'm', name: 'm' }],
      bad: [{ provider: 'bad', id: 'model', name: 'model' }],
      good: [{ provider: 'good', id: 'model', name: 'model' }],
    },
  });
  apply(h.ctx, { ...testConfig, disabledProviders: ['bad'] });
  const chunks = await collect(h.llm.stream(userOptions()));
  assert.equal(chunks.find(chunk => chunk.type === 'text-delta')?.text, 'good');
  assert.equal(h.routeCounts.get('bad/model'), undefined);
  h.dispose();
});

test('resolveConfig rejects invalid numeric fields and keeps defaults', () => {
  const defaults = resolveConfig({});
  assert.equal(defaults.maxTransientRetries, 2);
  assert.equal(defaults.maxFailoverAttempts, 4);
  const bad = resolveConfig({ maxTransientRetries: -1, retryInitialDelayMs: 'nope', failover: 'yes' });
  assert.equal(bad.maxTransientRetries, 2);
  assert.equal(bad.retryInitialDelayMs, 400);
  assert.equal(bad.failover, true);
});
