/**
 * Tool-schema compatibility helpers.
 *
 * DSH's tool authoring DSL compiles `{ title: { type: 'string', required: true } }`
 * into JSON Schema through `defineTool`. A hand-written third-party tool may
 * register the raw DSL object instead; strict providers then reject the request
 * ("required: true is not of type string"). This module compiles such leftovers
 * into valid JSON Schema and leaves already-valid schemas untouched.
 */

export function isPlainObject(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

const STANDARD_SCHEMA_KEYS = new Set([
  'type', 'properties', 'required', 'additionalProperties', 'items', 'prefixItems',
  'oneOf', 'anyOf', 'allOf', 'not', 'enum', 'const', 'default', 'description', 'title',
  'examples', 'format', 'minimum', 'maximum', 'minLength', 'maxLength', 'pattern',
  'minItems', 'maxItems', 'minProperties', 'maxProperties', 'uniqueItems', '$ref',
  '$defs', 'definitions', '$schema', '$id', 'nullable',
]);

function sameStringSet(list, set) {
  if (!Array.isArray(list)) return false;
  if (list.length !== set.size) return false;
  const seen = new Set();
  for (const item of list) {
    if (typeof item !== 'string' || seen.has(item) || !set.has(item)) return false;
    seen.add(item);
  }
  return true;
}

/**
 * Normalize one JSON-schema-shaped node recursively.
 * @returns {{ value: unknown, changed: boolean }}
 */
function normalizeNode(node) {
  if (!isPlainObject(node)) return { value: node, changed: false };
  const original = node;
  let value = node;
  let changed = false;
  const ensureClone = () => {
    if (!changed) {
      value = { ...original };
      changed = true;
    }
    return value;
  };

  // Author-DSL `type: 'json'` means "any JSON value"; JSON Schema spells that as an empty schema.
  if (node.type === 'json') {
    const clone = ensureClone();
    delete clone.type;
  }

  if (isPlainObject(node.properties)) {
    const required = new Set(
      Array.isArray(node.required) ? node.required.filter(item => typeof item === 'string') : [],
    );
    const newProperties = {};
    let propertiesChanged = false;
    for (const [key, propertySchema] of Object.entries(node.properties)) {
      const normalized = normalizeNode(propertySchema);
      let propValue = normalized.value;
      if (isPlainObject(propValue) && Object.hasOwn(propValue, 'required') && typeof propValue.required === 'boolean') {
        if (propValue.required === true) required.add(key);
        propValue = { ...propValue };
        delete propValue.required;
        propertiesChanged = true;
      }
      if (normalized.changed) propertiesChanged = true;
      newProperties[key] = propValue;
    }
    const hadRequired = node.required !== undefined;
    const requiredValid = Array.isArray(node.required) && sameStringSet(node.required, required);
    const nextRequired = required.size > 0 ? [...required] : undefined;
    const requiredChanged = required.size > 0 ? !requiredValid : hadRequired;
    const needsType = node.type === undefined;
    if (needsType || propertiesChanged || requiredChanged) {
      const clone = ensureClone();
      if (needsType) clone.type = 'object';
      if (propertiesChanged) clone.properties = newProperties;
      if (requiredChanged) {
        if (nextRequired !== undefined) clone.required = nextRequired;
        else delete clone.required;
      }
    }
  } else if (Array.isArray(node.required) && !node.required.every(item => typeof item === 'string')) {
    const clone = ensureClone();
    const strings = node.required.filter(item => typeof item === 'string');
    if (strings.length > 0) clone.required = strings;
    else delete clone.required;
  }

  if (node.items !== undefined) {
    if (Array.isArray(node.items)) {
      let itemsChanged = false;
      const items = node.items.map((item) => {
        const normalized = normalizeNode(item);
        if (normalized.changed) itemsChanged = true;
        return normalized.value;
      });
      if (itemsChanged) ensureClone().items = items;
    } else {
      const normalized = normalizeNode(node.items);
      if (normalized.changed) ensureClone().items = normalized.value;
    }
  }

  for (const keyword of ['oneOf', 'anyOf', 'allOf']) {
    if (!Array.isArray(node[keyword])) continue;
    let branchesChanged = false;
    const branches = node[keyword].map((branch) => {
      const normalized = normalizeNode(branch);
      if (normalized.changed) branchesChanged = true;
      return normalized.value;
    });
    if (branchesChanged) ensureClone()[keyword] = branches;
  }

  return { value: changed ? value : original, changed };
}

function looksLikeStandardSchema(schema) {
  // Root-level JSON Schema is identified by structural keywords, not by
  // annotation keys: an author-DSL property map may legitimately contain a
  // parameter named `title`, `description`, `default`, or `examples`.
  return ['type', 'properties', 'items', 'prefixItems', 'oneOf', 'anyOf', 'allOf',
    'not', '$ref', 'enum', 'const', 'additionalProperties']
    .some(key => Object.hasOwn(schema, key));
}

/**
 * Convert a tool `parameters` object into valid JSON Schema when it is a raw
 * author-DSL property map or contains legacy `required: true` markers.
 * Returns the same reference when no change is needed.
 */
export function normalizeToolParameters(schema) {
  if (!isPlainObject(schema)) return schema;

  if (looksLikeStandardSchema(schema)) {
    const { value, changed } = normalizeNode(schema);
    let result = changed ? value : schema;
    if (isPlainObject(result) && Object.hasOwn(result, 'required') && typeof result.required === 'boolean') {
      result = { ...result };
      delete result.required;
    }
    return result;
  }

  // Implicit author-DSL root: the object itself is the property map.
  const properties = {};
  const required = [];
  for (const [key, propertySchema] of Object.entries(schema)) {
    const normalized = normalizeNode(propertySchema);
    let propValue = normalized.value;
    if (isPlainObject(propValue) && typeof propValue.required === 'boolean') {
      if (propValue.required === true) required.push(key);
      propValue = { ...propValue };
      delete propValue.required;
    }
    properties[key] = propValue;
  }
  const result = { type: 'object', properties };
  if (required.length > 0) result.required = required;
  return result;
}

/**
 * Sanitize the `tools` array of one model request.
 * @returns a new array when any tool changed, otherwise `null`.
 */
export function sanitizeTools(tools) {
  if (!Array.isArray(tools) || tools.length === 0) return null;
  let changed = false;
  const out = new Array(tools.length);
  for (let index = 0; index < tools.length; index += 1) {
    const tool = tools[index];
    if (!isPlainObject(tool)) {
      out[index] = tool;
      continue;
    }
    const normalized = normalizeToolParameters(tool.parameters);
    if (normalized !== tool.parameters) {
      changed = true;
      out[index] = { ...tool, parameters: normalized };
    } else {
      out[index] = tool;
    }
  }
  return changed ? out : null;
}
