/**
 * Turn Guard — keep a turn alive when a model route fails.
 *
 * Applied at the LLM seam (`llm/stream`, `agent/request-error`) and at three
 * compatibility seams where third-party models/plugins previously broke turns:
 *
 *   1. tool schemas: raw author-DSL `parameters` registered by hand-written
 *      plugins are compiled to JSON Schema before reaching a provider;
 *   2. image request targets: providers/adapters using the old `{maxBytes}`
 *      budget shape are normalized before `attachments.readImageRequest`;
 *   3. model metadata: a missing/invalid `contextWindow` gets a safe fallback
 *      so model-switch compaction does not abort the turn.
 *
 * On a failed request it retries transient failures on the same route, then
 * fails over across other registered provider/model routes (skipping routes
 * that recently failed with quota/rate limits), transparently continuing the
 * same model stream. Conversation calls that recover on another route switch
 * the session's future model selection to the healthy route.
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { isPlainObject, normalizeToolParameters, sanitizeTools } from './schema.js';

export const name = 'dsh-turn-guard';
export const inject = ['llm'];

export const VERSION = '1.0.0';

const LLM_PATCH = Symbol.for('@local/dsh-turn-guard/llm.resolveModelInfo');
const ATTACH_PATCH = Symbol.for('@local/dsh-turn-guard/attachments.readImageRequest');

const DEFAULTS = Object.freeze({
  enabled: true,
  // same-route retries for transient failures inside one model call
  maxTransientRetries: 2,
  retryInitialDelayMs: 400,
  retryMaxDelayMs: 6000,
  maxAcceptedRetryAfterMs: 30000,
  // failover across routes
  failover: true,
  autoDiscover: true,
  fallbackModels: [],
  preferredProviders: [],
  disabledProviders: [],
  maxFailoverAttempts: 4,
  switchModelOnFailover: true,
  skipCoolingDownRoutes: true,
  catalogTimeoutMs: 4000,
  catalogTtlMs: 600000,
  // cooldowns for unhealthy routes
  quotaCooldownMs: 300000,
  rateLimitCooldownMs: 60000,
  authCooldownMs: 600000,
  modelErrorCooldownMs: 600000,
  transientCooldownMs: 15000,
  maxCooldownMs: 86400000,
  // compatibility guards
  sanitizeToolSchemas: true,
  normalizeImageTargets: true,
  defaultContextWindow: 1000000,
  // extend native step retries after the provider retry policy is exhausted
  extendNativeRetries: true,
  maxStepRecoveries: 6,
  stepRetryInitialDelayMs: 1000,
  stepRetryMaxDelayMs: 12000,
  maxRecoveryWindowMs: 90000,
  // status file under DSH_HOME/turn-guard/status.json
  writeStatus: true,
});

const TRANSIENT_CODES = new Set([
  'RATE_LIMIT', 'SERVER', 'TIMEOUT', 'TRANSPORT', 'STREAM_CLOSED',
  'EMPTY_RESPONSE', 'PI_AI_ERROR', 'UNKNOWN',
]);

// Module-level handle to the adapter's own resolveModelInfo captured when we patch the service.
let rawResolveModelInfo = null;

function positiveInt(value) {
  return Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

function firstPositiveInt(...values) {
  for (const value of values) {
    const n = positiveInt(value);
    if (n !== undefined) return n;
  }
  return undefined;
}

/**
 * Normalize a request-image target. Third-party adapters built for older DSH
 * versions pass `{maxBytes}` without the `maxImageBytes`/`imageTargetBytes`
 * fields that current `attachments.readImageRequest` requires.
 */
export function normalizeImageTarget(ref, target, fallbackMaxBytes) {
  const source = isPlainObject(target) ? target : {};
  const refWidth = positiveInt(ref?.width);
  const refHeight = positiveInt(ref?.height);
  const refBytes = positiveInt(ref?.bytes);
  const legacyBytes = positiveInt(source.maxBytes);
  const maxImageBytes = firstPositiveInt(
    source.maxImageBytes,
    legacyBytes,
    source.imageTargetBytes,
    refBytes,
    positiveInt(fallbackMaxBytes),
    4 * 1024 * 1024,
  );
  let imageTargetBytes = firstPositiveInt(
    source.imageTargetBytes,
    legacyBytes,
    maxImageBytes,
    refBytes,
  );
  if (imageTargetBytes > maxImageBytes) imageTargetBytes = maxImageBytes;
  const width = positiveInt(source.width) ?? refWidth ?? 2048;
  const height = positiveInt(source.height) ?? refHeight ?? 2048;
  if (
    source.width === width
    && source.height === height
    && source.maxImageBytes === maxImageBytes
    && source.imageTargetBytes === imageTargetBytes
  ) {
    return target;
  }
  return { ...source, width, height, maxImageBytes, imageTargetBytes };
}

function truncate(value, max) {
  const text = typeof value === 'string' ? value : String(value ?? '');
  return text.length > max ? `${text.slice(0, max)}…` : text;
}

function dshHome() {
  return process.env.DSH_HOME || join(homedir(), '.dsh');
}

function routeKey(route) {
  return `${route.provider}/${route.model}`;
}

function normalizeFailure(value) {
  if (value && typeof value === 'object') {
    if (value.failure && typeof value.failure === 'object' && typeof value.failure.message === 'string' && typeof value.failure.code === 'string') {
      return { ...value.failure };
    }
    if (typeof value.message === 'string' && typeof value.code === 'string') {
      const failure = { message: value.message, code: value.code };
      if (Number.isFinite(value.status)) failure.status = value.status;
      if (Number.isFinite(value.providerRetryAfterMs)) failure.providerRetryAfterMs = value.providerRetryAfterMs;
      if (typeof value.requestId === 'string' && value.requestId.length > 0) failure.requestId = value.requestId;
      // DSH's compaction-image-offload executor acts only when the terminal failure
      // still carries `offloadImages`. Dropping it here turns the route's recoverable
      // IMAGE_OFFLOAD_REQUIRED into a dead-end error in the agent loop.
      if (Number.isSafeInteger(value.offloadImages) && value.offloadImages > 0) {
        failure.offloadImages = value.offloadImages;
      }
      return failure;
    }
  }
  const message = value instanceof Error
    ? value.message
    : (typeof value === 'string' ? value : 'Unknown model request failure');
  return { message: message || 'Unknown model request failure', code: 'UNKNOWN' };
}

function isTransientFailure(failure) {
  const code = String(failure?.code ?? '').toUpperCase();
  if (TRANSIENT_CODES.has(code)) return true;
  if (code.startsWith('HTTP_')) {
    const status = Number(code.slice(5));
    if (status === 408 || status === 425 || status === 429 || status >= 500) return true;
  }
  const status = failure?.status;
  if (typeof status === 'number' && (status === 408 || status === 425 || status === 429 || status >= 500)) return true;
  return false;
}

/**
 * Parse a provider "available again at" timestamp from an error message,
 * e.g. `最近一个将于 2026/12/16 00:00:00 解禁`. Interpreted in local time.
 * @returns the earliest future timestamp in ms, or undefined.
 */
export function parseRetryAtMs(message, now = Date.now()) {
  if (typeof message !== 'string') return undefined;
  const re = /(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:[\sT]+)(\d{1,2}):(\d{2})(?::(\d{2}))?/g;
  let earliest;
  let match;
  while ((match = re.exec(message)) !== null) {
    const [, y, mo, d, h, mi, s] = match;
    const time = new Date(Number(y), Number(mo) - 1, Number(d), Number(h), Number(mi), Number(s ?? 0)).getTime();
    if (Number.isFinite(time) && time > now && (earliest === undefined || time < earliest)) earliest = time;
  }
  return earliest;
}

function errorFinish(failure) {
  return { type: 'finish', reason: { kind: 'error', failure } };
}

function abortedFinish() {
  return { type: 'finish', reason: { kind: 'aborted', failure: { message: 'Request aborted', code: 'ABORTED' } } };
}

function sleepAbortable(delayMs, signal) {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve(false);
      return;
    }
    let settled = false;
    const done = (ok) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      resolve(ok);
    };
    const onAbort = () => done(false);
    const timer = setTimeout(() => done(true), Math.max(1, delayMs));
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function withTimeout(promise, ms) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`timeout after ${ms}ms`)), ms);
  });
  return Promise.race([Promise.resolve(promise).finally(() => clearTimeout(timer)), timeout]);
}

function familyTokens(modelId) {
  const set = new Set();
  for (const token of String(modelId ?? '').toLowerCase().split(/[^a-z0-9]+/)) {
    if (token.length <= 1) continue;
    if (/^\d{3,}$/.test(token)) continue;
    set.add(token);
  }
  return set;
}

function isNonChatModel(id, name) {
  const text = `${id ?? ''} ${name ?? ''}`.toLowerCase();
  return /(embed|embedding|rerank|whisper|\btts\b|text-to-speech|speech|audio|transcri|moderation|dall-?e|gpt-image|image-gen|imagen|\bsora\b|video|\bveo\b|kling|\bflux\b|stable-diffusion|midjourney|seedream|seedance|\bmusic\b|\bsuno\b)/.test(text);
}

function requestHasImage(messages) {
  if (!Array.isArray(messages)) return false;
  for (const message of messages) {
    if (!message || !Array.isArray(message.content)) continue;
    for (const block of message.content) {
      if (block && block.type === 'image' && block.offloaded !== true) return true;
    }
  }
  return false;
}

function estimateRequestTokens(options) {
  let chars = 0;
  for (const message of options?.messages ?? []) {
    if (!message || !Array.isArray(message.content)) continue;
    for (const block of message.content) {
      if (!block || typeof block !== 'object') continue;
      if (typeof block.text === 'string') chars += block.text.length;
      else if (typeof block.arguments === 'string') chars += block.arguments.length;
      else if (block.type === 'image') chars += 2000;
      else chars += 80;
    }
  }
  if (typeof options?.system === 'string') chars += options.system.length;
  if (Array.isArray(options?.tools)) {
    try {
      chars += JSON.stringify(options.tools).length;
    } catch {
      /* ignore */
    }
  }
  return Math.ceil(chars / 3.5);
}

function parseFallbackEntry(entry, defaultProvider) {
  if (typeof entry === 'string') {
    const trimmed = entry.trim();
    if (trimmed === '') return undefined;
    const slash = trimmed.indexOf('/');
    if (slash <= 0 || slash === trimmed.length - 1) {
      return defaultProvider ? { provider: defaultProvider, model: trimmed } : undefined;
    }
    return { provider: trimmed.slice(0, slash), model: trimmed.slice(slash + 1) };
  }
  if (isPlainObject(entry) && typeof entry.provider === 'string' && typeof entry.model === 'string' && entry.provider && entry.model) {
    return { provider: entry.provider, model: entry.model };
  }
  return undefined;
}

function arrayOfStrings(value, fallback) {
  if (!Array.isArray(value)) return [...fallback];
  return value.filter(item => typeof item === 'string' && item.length > 0);
}

function positiveNumber(value, fallback) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : fallback;
}

function nonNegativeInteger(value, fallback) {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : fallback;
}

export function resolveConfig(raw) {
  const input = isPlainObject(raw) ? raw : {};
  const config = { ...DEFAULTS };
  for (const key of ['enabled', 'failover', 'autoDiscover', 'switchModelOnFailover', 'skipCoolingDownRoutes',
    'sanitizeToolSchemas', 'normalizeImageTargets', 'extendNativeRetries', 'writeStatus']) {
    if (typeof input[key] === 'boolean') config[key] = input[key];
  }
  config.fallbackModels = Array.isArray(input.fallbackModels) ? [...input.fallbackModels] : [];
  config.preferredProviders = arrayOfStrings(input.preferredProviders, []);
  config.disabledProviders = arrayOfStrings(input.disabledProviders, []);
  config.maxTransientRetries = nonNegativeInteger(input.maxTransientRetries, DEFAULTS.maxTransientRetries);
  config.maxFailoverAttempts = nonNegativeInteger(input.maxFailoverAttempts, DEFAULTS.maxFailoverAttempts);
  config.maxStepRecoveries = nonNegativeInteger(input.maxStepRecoveries, DEFAULTS.maxStepRecoveries);
  for (const key of ['retryInitialDelayMs', 'retryMaxDelayMs', 'maxAcceptedRetryAfterMs',
    'catalogTimeoutMs', 'catalogTtlMs', 'quotaCooldownMs', 'rateLimitCooldownMs', 'authCooldownMs',
    'modelErrorCooldownMs', 'transientCooldownMs', 'maxCooldownMs', 'defaultContextWindow',
    'stepRetryInitialDelayMs', 'stepRetryMaxDelayMs', 'maxRecoveryWindowMs']) {
    config[key] = positiveNumber(input[key], DEFAULTS[key]);
  }
  return config;
}

export function apply(ctx, rawConfig = {}) {
  const config = resolveConfig(rawConfig);
  const logger = ctx.logger ?? console;
  const logInfo = (...args) => {
    try {
      (logger.info ?? logger.log ?? (() => {})).apply(logger, args);
    } catch {
      /* logging must never break a request */
    }
  };
  const logWarn = (...args) => {
    try {
      (logger.warn ?? logger.info ?? logger.log ?? (() => {})).apply(logger, args);
    } catch {
      /* ignore */
    }
  };

  const health = new Map();
  const events = [];
  const normalizedTools = new Set();
  const hopOptions = new WeakSet();
  const hopDepth = new WeakMap();
  const stepRetries = new Map();
  const patches = {
    llmResolveModelInfo: false,
    attachmentsReadImageRequest: false,
    registryToolsNormalized: 0,
  };
  let catalog = null;
  let catalogLoading = null;
  let disposed = false;

  function pushEvent(kind, data = {}) {
    events.push({ at: new Date().toISOString(), kind, ...data });
    if (events.length > 80) events.splice(0, events.length - 80);
  }

  function buildStatus() {
    const healthSnapshot = {};
    for (const [key, entry] of health) healthSnapshot[key] = { ...entry };
    let providers = [];
    try {
      providers = (ctx.llm?.listProviders?.() ?? []).map(provider => provider.id);
    } catch {
      /* ignore */
    }
    return {
      plugin: name,
      version: VERSION,
      updatedAt: new Date().toISOString(),
      patches: { ...patches, normalizedTools: [...normalizedTools] },
      providers,
      health: healthSnapshot,
      events: events.slice(-50),
    };
  }

  function writeStatus() {
    if (!config.writeStatus) return;
    try {
      const dir = join(dshHome(), 'turn-guard');
      mkdirSync(dir, { recursive: true });
      writeFileSync(join(dir, 'status.json'), JSON.stringify(buildStatus(), null, 2), 'utf8');
    } catch {
      /* status is diagnostic only */
    }
  }

  function recordEvent(kind, data = {}) {
    pushEvent(kind, data);
    writeStatus();
  }

  // ── route health ──────────────────────────────────────────────────────────
  function healthOf(key) {
    let entry = health.get(key);
    if (!entry) {
      entry = {
        failures: 0,
        successCount: 0,
        cooldownUntil: 0,
        lastCode: '',
        lastMessage: '',
        lastFailureAt: 0,
        lastSuccessAt: 0,
      };
      health.set(key, entry);
    }
    return entry;
  }

  function isCooling(key) {
    const entry = health.get(key);
    return entry !== undefined && entry.cooldownUntil > Date.now();
  }

  function cooldownFor(failure, now = Date.now()) {
    const code = String(failure?.code ?? '').toUpperCase();
    const message = String(failure?.message ?? '');
    const resetAt = parseRetryAtMs(message, now);
    if (resetAt !== undefined) return Math.min(resetAt - now + 2000, config.maxCooldownMs);
    const retryAfter = Number(failure?.providerRetryAfterMs);
    if (Number.isFinite(retryAfter) && retryAfter > 0) {
      return Math.min(Math.max(Math.round(retryAfter), 1000), config.maxCooldownMs);
    }
    if (/QUOTA|BALANCE|INSUFFICIENT|PAYMENT|CREDIT|BILLING/.test(code)
      || /insufficient\s+(?:quota|balance|credits?)|余额不足|积分不足|in\s+ar?rears/i.test(message)) {
      return config.quotaCooldownMs;
    }
    if (code === 'RATE_LIMIT' || /rate[ _-]?limit|too many requests|限流|排队/i.test(message)) {
      return config.rateLimitCooldownMs;
    }
    if (code === 'AUTH' || /CREDENTIAL|SIGN_IN|ACCOUNT_TOKEN|INVALID_CREDENTIAL|NO_CREDENTIAL/.test(code)) {
      return config.authCooldownMs;
    }
    if (/UNKNOWN_MODEL|NO_ADAPTER|MODEL_UNSUPPORTED|INVALID_REQUEST|UNSUPPORTED/.test(code)) {
      return config.modelErrorCooldownMs;
    }
    return config.transientCooldownMs;
  }

  function recordFailure(key, failure, now = Date.now()) {
    const entry = healthOf(key);
    entry.failures += 1;
    entry.lastCode = String(failure?.code ?? '');
    entry.lastMessage = truncate(failure?.message ?? '', 300);
    entry.lastFailureAt = now;
    const until = now + cooldownFor(failure, now);
    if (until > entry.cooldownUntil) entry.cooldownUntil = until;
  }

  function recordSuccess(key) {
    const entry = healthOf(key);
    entry.failures = 0;
    entry.cooldownUntil = 0;
    entry.lastCode = '';
    entry.successCount += 1;
    entry.lastSuccessAt = Date.now();
  }

  // ── candidate discovery ───────────────────────────────────────────────────
  function invalidateCatalog() {
    catalog = null;
  }

  async function loadCatalog() {
    const now = Date.now();
    if (catalog !== null) {
      // If any provider failed to answer (timeout/error), retry it sooner than the normal TTL.
      const ttl = catalog.failed.size === 0 ? config.catalogTtlMs : Math.min(config.catalogTtlMs, 30000);
      if (now - catalog.at < ttl) return catalog.map;
    }
    if (catalogLoading !== null) return catalogLoading;
    catalogLoading = (async () => {
      const map = new Map();
      const failed = new Set();
      let providers = [];
      try {
        providers = ctx.llm.listProviders();
      } catch {
        providers = [];
      }
      const allowed = providers
        .map(provider => provider.id)
        .filter(id => typeof id === 'string' && !config.disabledProviders.includes(id));
      await Promise.all(allowed.map(async (provider) => {
        try {
          const models = await withTimeout(ctx.llm.listModels(provider), config.catalogTimeoutMs);
          map.set(provider, Array.isArray(models) ? models : []);
        } catch {
          map.set(provider, []);
          failed.add(provider);
        }
      }));
      catalog = { at: Date.now(), map, failed };
      return map;
    })();
    try {
      return await catalogLoading;
    } finally {
      catalogLoading = null;
    }
  }

  async function discoverCandidates(options, primary) {
    const primaryKey = routeKey(primary);
    const seen = new Set([primaryKey]);
    const result = [];
    const push = (provider, modelOrId, explicit) => {
      const model = typeof modelOrId === 'string' ? modelOrId : modelOrId?.id;
      if (typeof provider !== 'string' || typeof model !== 'string' || provider === '' || model === '') return;
      const key = `${provider}/${model}`;
      if (seen.has(key)) return;
      seen.add(key);
      result.push({ provider, model, explicit });
    };

    for (const entry of config.fallbackModels) {
      const parsed = parseFallbackEntry(entry, primary.provider);
      if (parsed) push(parsed.provider, parsed.model, true);
    }

    if (config.autoDiscover) {
      let map;
      try {
        map = await loadCatalog();
      } catch {
        map = new Map();
      }
      const primaryFamily = familyTokens(primary.model);
      const needImage = requestHasImage(options.messages);
      const preferred = config.preferredProviders;
      const scored = [];
      for (const [provider, models] of map) {
        if (config.disabledProviders.includes(provider)) continue;
        for (const model of models) {
          if (!model || typeof model.id !== 'string' || model.id === '') continue;
          const key = `${provider}/${model.id}`;
          if (key === primaryKey || seen.has(key)) continue;
          if (isNonChatModel(model.id, model.name)) continue;
          const modalities = Array.isArray(model.inputModalities) ? model.inputModalities : undefined;
          if (needImage && !(modalities !== undefined && modalities.includes('image'))) continue;
          const tokens = familyTokens(model.id);
          let overlap = 0;
          for (const token of tokens) if (primaryFamily.has(token)) overlap += 1;
          let score = Math.min(overlap, 4) * 8;
          if (tokens.has('flash')) score += 3;
          if (provider === primary.provider) score -= 25;
          else score += 10;
          const preferredIndex = preferred.indexOf(provider);
          if (preferredIndex >= 0) score += 40 - preferredIndex * 2;
          const entry = health.get(key);
          if (entry && entry.successCount > 0) score += Math.min(15, entry.successCount * 3);
          if (modalities !== undefined && modalities.includes('image') && !needImage) score += 1;
          scored.push({ provider, model: model.id, score });
        }
      }
      scored.sort((a, b) => b.score - a.score || a.provider.localeCompare(b.provider) || a.model.localeCompare(b.model));
      for (const candidate of scored) push(candidate.provider, candidate.model, false);
    }

    const now = Date.now();
    const explicit = [];
    const autoHealthy = [];
    const autoCooling = [];
    for (const candidate of result) {
      if (candidate.explicit) {
        explicit.push(candidate);
        continue;
      }
      const entry = health.get(routeKey(candidate));
      if (entry && entry.cooldownUntil > now) autoCooling.push(candidate);
      else autoHealthy.push(candidate);
    }
    return [...explicit, ...autoHealthy, ...autoCooling];
  }

  async function prepareFallback(options, candidate, signal) {
    let info;
    try {
      const resolver = rawResolveModelInfo ?? ctx.llm.resolveModelInfo;
      info = await resolver.call(ctx.llm, candidate.provider, candidate.model, signal);
    } catch (error) {
      if (signal?.aborted) return null;
      recordEvent('candidate-skip', {
        route: routeKey(candidate),
        reason: 'resolve-failed',
        error: truncate(error?.message ?? String(error), 160),
      });
      return null;
    }
    const needImage = requestHasImage(options.messages);
    if (needImage && Array.isArray(info?.inputModalities) && !info.inputModalities.includes('image')) {
      recordEvent('candidate-skip', { route: routeKey(candidate), reason: 'no-image-support' });
      return null;
    }
    const approxTokens = estimateRequestTokens(options);
    const contextWindow = info?.context?.contextWindow;
    if (Number.isInteger(contextWindow) && contextWindow > 0 && approxTokens > contextWindow) {
      recordEvent('candidate-skip', {
        route: routeKey(candidate),
        reason: 'context-too-small',
        approxTokens,
        contextWindow,
      });
      return null;
    }
    const next = { ...options, provider: candidate.provider, model: candidate.model };
    if (next.reasoningEffort !== undefined) {
      const efforts = info?.reasoning?.efforts;
      if (!Array.isArray(efforts) || !efforts.some(effort => effort && effort.id === next.reasoningEffort)) {
        delete next.reasoningEffort;
      }
    }
    if (typeof next.maxTokens === 'number') {
      let cap = next.maxTokens;
      if (typeof info?.defaultMaxTokens === 'number' && info.defaultMaxTokens > 0) {
        cap = Math.min(cap, info.defaultMaxTokens);
      }
      if (Number.isInteger(contextWindow) && contextWindow > 0) {
        cap = Math.min(cap, Math.floor(contextWindow / 2));
      }
      if (cap >= 1 && cap !== next.maxTokens) next.maxTokens = Math.floor(cap);
    }
    return {
      provider: candidate.provider,
      model: candidate.model,
      reasoningEffort: next.reasoningEffort,
      options: next,
    };
  }

  function maybeSelectFallback(options, prepared) {
    if (!config.switchModelOnFailover) return;
    if (options.purpose !== undefined) return; // auxiliary call (compaction/title/etc.)
    if (options.sessionId === undefined) return;
    let agents;
    try {
      agents = typeof ctx.get === 'function' ? ctx.get('agents') : undefined;
    } catch {
      agents = undefined;
    }
    let agent;
    try {
      agent = agents?.get?.(options.sessionId);
    } catch {
      agent = undefined;
    }
    if (!agent || typeof agent.model?.select !== 'function') return;
    const selection = { provider: prepared.provider, model: prepared.model };
    if (prepared.reasoningEffort !== undefined) selection.reasoningEffort = prepared.reasoningEffort;
    try {
      agent.model.select(selection);
      recordEvent('model-selected', {
        sessionId: String(options.sessionId),
        provider: prepared.provider,
        model: prepared.model,
      });
    } catch (error) {
      logWarn(`turn-guard: could not persist failover selection: ${truncate(error?.message ?? error, 160)}`);
    }
  }

  // ── streaming attempt machinery ───────────────────────────────────────────
  async function* tryStream(open, signal) {
    let contentSeen = false;
    let failure = null;
    try {
      const iterable = open();
      for await (const chunk of iterable) {
        if (chunk && chunk.type === 'finish') {
          const reason = chunk.reason;
          if (reason && reason.kind === 'error') {
            failure = normalizeFailure(reason.failure);
            break;
          }
          if (reason && reason.kind === 'aborted') {
            if (signal?.aborted) return { status: 'aborted', contentSeen };
            failure = normalizeFailure(reason.failure ?? { message: 'Request aborted', code: 'ABORTED' });
            break;
          }
          yield chunk;
          return { status: 'ok', contentSeen: true };
        }
        contentSeen = true;
        yield chunk;
      }
    } catch (error) {
      failure = normalizeFailure(error);
    }
    if (signal?.aborted) return { status: 'aborted', contentSeen };
    if (failure === null) return { status: 'ok', contentSeen };
    return { status: 'error', failure, contentSeen };
  }

  function computeRetryDelay(failure, attempt) {
    const retryAfter = Number(failure?.providerRetryAfterMs);
    if (Number.isFinite(retryAfter) && retryAfter > 0 && retryAfter <= config.maxAcceptedRetryAfterMs) {
      return Math.max(50, Math.round(retryAfter));
    }
    const base = config.retryInitialDelayMs * (2 ** attempt);
    const capped = Math.min(base, config.retryMaxDelayMs);
    return Math.max(10, Math.round(capped * (0.85 + Math.random() * 0.3)));
  }

  async function* runRecovery(options, openPrimary) {
    const signal = options.signal;
    const primary = { provider: options.provider, model: options.model };
    const primaryKey = routeKey(primary);
    let skippedPrimary = false;
    let candidatePool = [];

    if (config.failover && config.skipCoolingDownRoutes && isCooling(primaryKey)) {
      candidatePool = await discoverCandidates(options, primary);
      const usable = candidatePool.filter((candidate) => !isCooling(routeKey(candidate)));
      if (usable.length > 0) skippedPrimary = true;
    }

    let primaryFailure = null;
    let lastFailure = null;

    if (!skippedPrimary) {
      for (let attempt = 0; attempt <= config.maxTransientRetries; attempt += 1) {
        if (signal?.aborted) {
          yield abortedFinish();
          return;
        }
        let open;
        if (attempt === 0) {
          open = openPrimary;
        } else {
          hopDepth.set(options, (hopDepth.get(options) ?? 0) + 1);
          open = () => ctx.llm.stream(options);
        }
        let outcome;
        try {
          outcome = yield* tryStream(open, signal);
        } finally {
          if (attempt > 0) {
            const depth = (hopDepth.get(options) ?? 1) - 1;
            if (depth > 0) hopDepth.set(options, depth);
            else hopDepth.delete(options);
          }
        }
        if (outcome.status === 'ok') {
          if (attempt > 0) recordEvent('retry-ok', { route: primaryKey, attempts: attempt + 1 });
          recordSuccess(primaryKey);
          return;
        }
        if (outcome.status === 'aborted') {
          yield abortedFinish();
          return;
        }
        const failure = outcome.failure;
        if (primaryFailure === null) primaryFailure = failure;
        lastFailure = failure;
        // A route-image budget rejection is a durable repair request for
        // DSH's compaction-image-offload executor, not a sick provider:
        // pass the failure (with offloadImages) straight back to the agent
        // loop instead of cooling the route, retrying, or failing over.
        if (failure.code === 'IMAGE_OFFLOAD_REQUIRED' && failure.offloadImages !== undefined) {
          recordEvent('image-offload-required', {
            route: primaryKey,
            phase: 'primary',
            attempt: attempt + 1,
            offloadImages: failure.offloadImages,
          });
          yield errorFinish(failure);
          return;
        }
        recordFailure(primaryKey, failure);
        recordEvent('failure', {
          route: primaryKey,
          phase: 'primary',
          attempt: attempt + 1,
          code: failure.code,
          message: truncate(failure.message, 200),
          cooldownUntil: healthOf(primaryKey).cooldownUntil,
          contentSeen: outcome.contentSeen,
        });
        logWarn(`turn-guard: ${primaryKey} attempt ${attempt + 1} failed [${failure.code}] ${truncate(failure.message, 160)}`);
        if (outcome.contentSeen) {
          yield errorFinish(failure);
          return;
        }
        if (attempt >= config.maxTransientRetries || !isTransientFailure(failure)) break;
        const delayMs = computeRetryDelay(failure, attempt);
        recordEvent('retry-wait', { route: primaryKey, attempt: attempt + 1, delayMs });
        const slept = await sleepAbortable(delayMs, signal);
        if (!slept) {
          yield abortedFinish();
          return;
        }
      }
    } else {
      recordEvent('skip-cooling', {
        route: primaryKey,
        cooldownUntil: healthOf(primaryKey).cooldownUntil,
      });
    }

    if (config.failover) {
      if (candidatePool.length === 0) candidatePool = await discoverCandidates(options, primary);
      let tried = 0;
      for (const candidate of candidatePool) {
        if (tried >= config.maxFailoverAttempts) break;
        if (signal?.aborted) {
          yield abortedFinish();
          return;
        }
        const prepared = await prepareFallback(options, candidate, signal);
        if (!prepared) continue;
        tried += 1;
        hopOptions.add(prepared.options);
        let outcome;
        try {
          outcome = yield* tryStream(() => ctx.llm.stream(prepared.options), signal);
        } finally {
          hopOptions.delete(prepared.options);
        }
        if (outcome.status === 'ok') {
          recordSuccess(routeKey(candidate));
          recordEvent('failover-ok', {
            from: primaryKey,
            to: routeKey(candidate),
            purpose: options.purpose ?? 'main',
          });
          logInfo(`turn-guard: recovered ${primaryKey} by failing over to ${routeKey(candidate)}`);
          maybeSelectFallback(options, prepared);
          return;
        }
        if (outcome.status === 'aborted') {
          yield abortedFinish();
          return;
        }
        const failure = outcome.failure;
        if (failure.code === 'IMAGE_OFFLOAD_REQUIRED' && failure.offloadImages !== undefined) {
          recordEvent('image-offload-required', {
            route: routeKey(candidate),
            phase: 'failover',
            attempt: tried,
            offloadImages: failure.offloadImages,
          });
          yield errorFinish(failure);
          return;
        }
        recordFailure(routeKey(candidate), failure);
        recordEvent('failure', {
          route: routeKey(candidate),
          phase: 'failover',
          attempt: tried,
          code: failure.code,
          message: truncate(failure.message, 200),
          cooldownUntil: healthOf(routeKey(candidate)).cooldownUntil,
          contentSeen: outcome.contentSeen,
        });
        logWarn(`turn-guard: fallback ${routeKey(candidate)} failed [${failure.code}] ${truncate(failure.message, 160)}`);
        if (outcome.contentSeen) {
          yield errorFinish(failure);
          return;
        }
        lastFailure = failure;
      }
    }

    const finalFailure = primaryFailure ?? lastFailure ?? { message: 'LLM request failed', code: 'UNKNOWN' };
    recordEvent('exhausted', {
      primary: primaryKey,
      code: finalFailure.code,
      message: truncate(finalFailure.message, 200),
    });
    logWarn(`turn-guard: all routes failed for ${primaryKey} [${finalFailure.code}]`);
    yield errorFinish(finalFailure);
  }

  function guarded(options, next) {
    return (async function* guardedStream() {
      if (!config.enabled || hopOptions.has(options) || (hopDepth.get(options) ?? 0) > 0) {
        yield* next();
        return;
      }
      let runOptions = options;
      let openPrimary = () => next();
      if (config.sanitizeToolSchemas && Array.isArray(options.tools) && options.tools.length > 0) {
        const sanitized = sanitizeTools(options.tools);
        if (sanitized !== null) {
          runOptions = { ...options, tools: sanitized };
          hopOptions.add(runOptions);
          openPrimary = () => ctx.llm.stream(runOptions);
          recordEvent('tool-schema-wire-normalized', { toolCount: sanitized.length });
        }
      }
      try {
        yield* runRecovery(runOptions, openPrimary);
      } finally {
        if (runOptions !== options) hopOptions.delete(runOptions);
      }
    })();
  }

  // ── agent/request-error: extend native retries after the provider policy is exhausted
  function pruneStepRetries(now) {
    if (stepRetries.size <= 200) return;
    for (const [key, state] of stepRetries) {
      if (now - state.startedAt > config.maxRecoveryWindowMs * 2) stepRetries.delete(key);
    }
    while (stepRetries.size > 200) {
      const first = stepRetries.keys().next().value;
      stepRetries.delete(first);
    }
  }

  async function onRequestError(payload, next) {
    let decision;
    try {
      decision = await next();
    } catch (error) {
      throw error;
    }
    if (decision) return decision;
    if (!config.enabled || !config.extendNativeRetries) return decision;
    const { agent, turn, step, failure, signal } = payload ?? {};
    if (!failure || signal?.aborted) return decision;
    if (!isTransientFailure(failure)) return decision;
    const now = Date.now();
    const key = `${agent?.id ?? '?'}:${turn}:${step}`;
    let state = stepRetries.get(key);
    if (!state) {
      state = { count: 0, startedAt: now };
      stepRetries.set(key, state);
      pruneStepRetries(now);
    }
    if (state.count >= config.maxStepRecoveries) return decision;
    if (now - state.startedAt >= config.maxRecoveryWindowMs) return decision;
    state.count += 1;
    const delayMs = Math.min(
      config.stepRetryInitialDelayMs * (2 ** (state.count - 1)),
      config.stepRetryMaxDelayMs,
    );
    recordEvent('step-retry-wait', {
      sessionId: agent?.id !== undefined ? String(agent.id) : undefined,
      turn,
      step,
      provider: payload.provider,
      code: failure.code,
      retry: state.count,
      delayMs,
    });
    const slept = await sleepAbortable(delayMs, signal);
    if (!slept) return decision;
    logInfo(`turn-guard: extending retry after [${failure.code}] (step retry ${state.count})`);
    return { kind: 'retry' };
  }

  // ── compatibility patches ─────────────────────────────────────────────────
  function normalizeRegisteredTools(toolsService) {
    let all;
    try {
      all = toolsService.getAll();
    } catch {
      return;
    }
    if (!Array.isArray(all)) return;
    let changedCount = 0;
    for (const tool of all) {
      if (!tool || typeof tool.name !== 'string' || !isPlainObject(tool.parameters)) continue;
      try {
        const normalized = normalizeToolParameters(tool.parameters);
        if (normalized !== tool.parameters) {
          tool.parameters = normalized;
          normalizedTools.add(tool.name);
          changedCount += 1;
        }
      } catch {
        /* fall through to wire sanitization */
      }
    }
    if (changedCount > 0) {
      patches.registryToolsNormalized += changedCount;
      recordEvent('tool-schema-normalized', { toolCount: changedCount, changed: changedCount });
    }
  }

  const statusTool = {
    name: 'turn_guard_status',
    description: 'Show turn-guard resilience status: recently failed or cooling-down model routes, retries and failovers, normalized tools, and active compatibility hooks.',
    parameters: {
      type: 'object',
      properties: {
        probe: {
          type: 'boolean',
          description: 'Also load the live provider/model catalog used for automatic failover and include its summary.',
        },
      },
      additionalProperties: false,
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        properties: { text: { type: 'string' } },
        required: ['text'],
      },
      render: (_args, value) => [{ type: 'text', text: value.text }],
    },
    async execute(args) {
      const status = buildStatus();
      if (args && args.probe === true) {
        const map = await loadCatalog();
        const summary = {};
        for (const [provider, models] of map) {
          const list = Array.isArray(models) ? models : [];
          summary[provider] = {
            count: list.length,
            sample: list.slice(0, 12).map((model) => {
              const entry = { id: model?.id };
              if (Array.isArray(model?.inputModalities)) entry.input = model.inputModalities;
              return entry;
            }),
          };
        }
        status.catalog = summary;
      }
      return { text: JSON.stringify(status, null, 2) };
    },
  };

  // Tools registry: fix already-registered raw schemas in place + expose status tool.
  try {
    ctx.inject(['tools'], (scoped) => {
      normalizeRegisteredTools(scoped.tools);
      scoped.on('tools/change', () => normalizeRegisteredTools(scoped.tools));
      try {
        scoped.tools.register(statusTool);
      } catch (error) {
        recordEvent('status-tool-register-failed', { error: truncate(error?.message ?? error, 160) });
      }
    });
  } catch (error) {
    logWarn(`turn-guard: tools hook unavailable: ${truncate(error?.message ?? error, 160)}`);
  }

  // Attachments: normalize legacy request-image targets.
  if (config.normalizeImageTargets) {
    try {
      ctx.inject(['attachments'], (scoped) => {
        scoped.effect(() => {
          const store = scoped.attachments;
          if (!store || typeof store.readImageRequest !== 'function') return undefined;
          const previousEntry = store[ATTACH_PATCH];
          const original = store.readImageRequest;
          const patched = function patchedReadImageRequest(ref, target, signal) {
            let normalized = target;
            try {
              normalized = normalizeImageTarget(ref, target, store.imageLimits?.maxImageBytes);
            } catch {
              normalized = target;
            }
            return original.call(this, ref, normalized, signal);
          };
          try {
            store.readImageRequest = patched;
          } catch (error) {
            recordEvent('patch-failed', { target: 'attachments.readImageRequest', error: truncate(error?.message ?? error, 160) });
            return undefined;
          }
          const ownEntry = { original, patched };
          store[ATTACH_PATCH] = ownEntry;
          patches.attachmentsReadImageRequest = true;
          recordEvent('patch', { target: 'attachments.readImageRequest' });
          return () => {
            try {
              if (store.readImageRequest === patched) {
                store.readImageRequest = original;
              }
              if (store[ATTACH_PATCH] === ownEntry) delete store[ATTACH_PATCH];
            } catch {
              /* ignore */
            }
          };
        }, 'turn-guard: image request target compatibility');
      });
    } catch (error) {
      logWarn(`turn-guard: attachments hook unavailable: ${truncate(error?.message ?? error, 160)}`);
    }
  }

  // LLM model metadata: fill a safe context window when the adapter declares none.
  const llm = ctx.llm;
  if (llm && typeof llm.resolveModelInfo === 'function') {
    try {
      ctx.effect(() => {
        const previousEntry = llm[LLM_PATCH];
        const original = llm.resolveModelInfo;
        const trueOriginal = previousEntry?.original ?? original;
        const fallbackWindow = Math.max(1000, Math.round(config.defaultContextWindow));
        const patched = async function patchedResolveModelInfo(provider, model, signal) {
          try {
            const info = await original.call(this ?? llm, provider, model, signal);
            if (info && typeof info === 'object') {
              const cw = info.context?.contextWindow;
              if (!(Number.isInteger(cw) && cw > 0)) {
                return { ...info, context: { contextWindow: fallbackWindow } };
              }
            }
            return info;
          } catch (error) {
            if (signal?.aborted) throw error;
            recordEvent('model-info-fallback', {
              route: `${provider}/${model}`,
              error: truncate(error?.message ?? error, 160),
            });
            return { provider, id: model, name: model, context: { contextWindow: fallbackWindow } };
          }
        };
        try {
          llm.resolveModelInfo = patched;
        } catch (error) {
          recordEvent('patch-failed', { target: 'llm.resolveModelInfo', error: truncate(error?.message ?? error, 160) });
          return undefined;
        }
        rawResolveModelInfo = trueOriginal;
        const ownEntry = { original, patched };
        llm[LLM_PATCH] = ownEntry;
        patches.llmResolveModelInfo = true;
        recordEvent('patch', { target: 'llm.resolveModelInfo' });
        return () => {
          try {
            if (llm.resolveModelInfo === patched) {
              llm.resolveModelInfo = original;
            }
            if (llm[LLM_PATCH] === ownEntry) delete llm[LLM_PATCH];
            if (rawResolveModelInfo === trueOriginal) rawResolveModelInfo = null;
          } catch {
            /* ignore */
          }
        };
      }, 'turn-guard: model context window fallback');
    } catch (error) {
      logWarn(`turn-guard: llm hook unavailable: ${truncate(error?.message ?? error, 160)}`);
    }
  }

  // ── event listeners ───────────────────────────────────────────────────────
  ctx.on('llm/stream', (options, next) => guarded(options, next));
  ctx.on('agent/request-error', (payload, next) => onRequestError(payload, next));
  ctx.on('llm/adapters-updated', () => invalidateCatalog());
  ctx.on('llm/models-updated', () => invalidateCatalog());
  ctx.effect(() => () => {
    disposed = true;
    pushEvent('disposed', {});
    writeStatus();
  }, 'turn-guard: lifecycle');

  recordEvent('activated', {
    enabled: config.enabled,
    maxTransientRetries: config.maxTransientRetries,
    maxFailoverAttempts: config.maxFailoverAttempts,
    autoDiscover: config.autoDiscover,
    fallbackModels: config.fallbackModels.length,
    defaultContextWindow: config.defaultContextWindow,
  });
  logInfo(`turn-guard ${VERSION} active (transient retries ${config.maxTransientRetries}, failover ${config.failover ? `up to ${config.maxFailoverAttempts}` : 'off'})`);
}
