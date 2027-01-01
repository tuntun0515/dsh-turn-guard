# 回合守护 · Turn guard

一个面向 DeepSeek Harness（DSH）的 Host 插件：**让模型路由失败不再结束当前回合**。

## 它解决什么

| 之前看到的失败 | 根因 | 这个插件怎么处理 |
|---|---|---|
| `QUOTA_EXCEEDED`（某模型所有账号限流） | 渠道账号池整体限流，原生重试不包含 `QUOTA` | 自动故障转移：同一回合内改用其它可用 provider/模型；该路线进入冷却（优先按报错里的解禁时间），后续请求直接走健康路线 |
| `ACCOUNT_QUOTA` / `VIBEDEV_INSUFFICIENT_BALANCE` / `VIBEDEV_SIGN_IN_REQUIRED` | 账号余额不足或不可用 | 同上，立刻换路线，不再这一轮直接失败 |
| `SERVER 502` / `TIMEOUT` / `TRANSPORT` / `STREAM_CLOSED` / `RATE_LIMIT` 等临时故障 | 原生只重试 5 次（约 15 秒），长时间抖动就会失败 | 调用内先同路线退避重试（默认 2 次，尊重 `Retry-After`），再换路线；原生 step 重试耗尽后还可以继续兜底重试（默认 6 次、90 秒窗口内） |
| `INVALID_REQUEST`：`memory_write` 的 `/title` schema 不合法 | `dsh-memory` 没有经过 `defineTool` 编译，直接注册了作者 DSL（`required: true` 等） | 1）已修复 `dsh-memory` 自身；2）插件在工具注册表和模型请求出口双层把这类 schema 编译成标准 JSON Schema |
| `INVALID_ATTACHMENT_REF`：`Image request maxImageBytes must be a positive integer` | 第三方适配器仍按旧版预算 `{ maxBytes }` 调 `attachments.readImageRequest` | 包装 `attachments.readImageRequest`，把旧式/缺字段的 target 归一化为当前版本要求的 `width/height/maxImageBytes/imageTargetBytes` |
| `MODEL_SWITCH_COMPACTION_FAILED`：`no context capacity for <route>` | 切换模型时压缩引擎需要 `contextWindow`，适配器没声明就抛错 | 包装 `llm.resolveModelInfo`：缺少/非法 `contextWindow`（或解析本身报错）时给出兜底窗口值，让切换继续 |
| `MODEL_SWITCH_COMPACTION_FAILED`：压缩摘要请求打到限流模型 | 摘要调用走 `ctx.llm.stream()`，目标仍是旧路线 | 摘要调用同样经过故障转移；因 `purpose: 'compaction'` 是辅助调用，不会修改会话的模型选择 |
| `INVALID_REQUEST`：`buddy: 工具定义不合规` | 同 schema 问题 | schema 归一化后工具定义合法 |
| 切换模型后会话卡死 | —— | 正常对话请求在某条备用路线成功后，自动 `agent.model.select()` 到该路线，后续步骤稳定使用健康模型（会显示 DSH 原生的模型切换提示） |

## 工作方式

- **入口**：`llm/stream` waterfall（覆盖主对话、压缩摘要、标题生成等所有流式模型调用）与 `agent/request-error`（扩展 step 级重试）。
- **重试顺序**：首选路线 →（临时错误）同路线退避重试 → 依次尝试候选路线 → 全部失败才把原始失败作为 `finish: error` 交回 DSH。
- **内容保护**：只在该次尝试**尚未输出任何内容块**时重试/切换；已输出部分内容后失败会原样交给原生重试机制，避免重复文本。
- **候选路线**：
  1. `config.fallbackModels`：显式列表，优先级最高，如 `["codearts/deepseek-v4.1-flash", "lobsterai/deepseek-flash"]` 或 `[{ provider: "...", model: "..." }]`；
  2. 自动发现（`autoDiscover: true`，默认开启）：通过 `ctx.llm.listProviders()/listModels()` 读取当前所有已注册路线并打分：同模型家族优先、跨 provider 优先、`preferredProviders` 加权、有成功记录的路线加权；跳过明显非对话模型（embedding/图片/视频/语音等）；请求含图片时只考虑声明支持 image 的模型；过滤上下文窗口明显不够的模型。
  3. 冷却中的路线排到最后，健康路线先用；若首选路线仍在冷却且存在健康候选，则**直接**走候选（避免每次先撞一次墙）。
- **参数兼容**：故障转移时去掉候选不支持的 `reasoningEffort`，并按候选的 `defaultMaxTokens`/上下文上限收窄 `maxTokens`。
- **非侵入**：辅助调用（`purpose` 非空，例如压缩摘要）失败切换后不会改动会话模型选择；正常对话切换成功后才会 `model.select`。

## 配置

在 profile 的 `cordis.patch.yml` 中覆盖本插件这一行的 `config`（行 id：`dsh-turn-guard`）。所有字段均可省略：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `enabled` | `true` | 总开关；关闭时所有监听直接透传 |
| `maxTransientRetries` | `2` | 单次模型调用内，同路线对临时错误的额外重试次数 |
| `retryInitialDelayMs` / `retryMaxDelayMs` | `400` / `6000` | 同路线退避指数间隔（毫秒） |
| `maxAcceptedRetryAfterMs` | `30000` | 提供商 `Retry-After` 不超过该值时才等待，否则改用本地退避/换路线 |
| `failover` | `true` | 是否启用跨路线故障转移 |
| `autoDiscover` | `true` | 是否自动发现候选路线 |
| `fallbackModels` | `[]` | 显式候选顺序，字符串 `"provider/model"` 或 `{provider, model}` |
| `preferredProviders` | `[]` | 自动候选排序时优先的 provider id 列表 |
| `disabledProviders` | `[]` | 自动候选中排除的 provider id 列表 |
| `maxFailoverAttempts` | `4` | 单个回合内最多尝试的候选数 |
| `switchModelOnFailover` | `true` | 对话在候选路线成功后，把会话后续模型切到该路线 |
| `skipCoolingDownRoutes` | `true` | 首选路线冷却中且有健康候选时直接跳过首选 |
| `catalogTimeoutMs` / `catalogTtlMs` | `4000` / `600000` | 候选目录拉取超时与缓存时长（毫秒） |
| `quotaCooldownMs` | `300000` | 通用额度/余额类失败冷却（毫秒） |
| `rateLimitCooldownMs` | `60000` | 限流类（非具体解禁时间）冷却 |
| `authCooldownMs` / `modelErrorCooldownMs` | `600000` | 凭据/模型类错误冷却 |
| `transientCooldownMs` | `15000` | 临时错误冷却 |
| `maxCooldownMs` | `86400000` | 冷却上限（报错里带解禁时间时优先用它，最多一天） |
| `sanitizeToolSchemas` | `true` | 修复不合规工具 schema（注册表内原地修复 + 请求出口兜底） |
| `normalizeImageTargets` | `true` | 归一化旧式图片请求预算 |
| `defaultContextWindow` | `1000000` | 适配器没声明上下文窗口时的兜底值（只用于压缩/切换计算） |
| `extendNativeRetries` | `true` | 原生 step 重试耗尽后继续兜底重试 |
| `maxStepRecoveries` / `stepRetryInitialDelayMs` / `stepRetryMaxDelayMs` / `maxRecoveryWindowMs` | `6` / `1000` / `12000` / `90000` | step 级兜底重试次数、退避与总时间窗（毫秒） |
| `writeStatus` | `true` | 是否写诊断状态文件 |

## 诊断

- 状态文件：`%USERPROFILE%\.dsh\turn-guard\status.json`（或 `DSH_HOME/turn-guard/status.json`，可用 `writeStatus: false` 关闭）。内容包括已生效的补丁、被修复的工具名、已注册 provider、各路线健康/冷却状态，以及最近 50 条事件（`failure` / `retry-wait` / `retry-ok` / `skip-cooling` / `failover-ok` / `model-selected` / `exhausted` 等）。
- 工具：`turn_guard_status`，返回同样内容的 JSON 文本，便于在会话里查看最近发生了什么；传 `{ "probe": true }` 会额外加载一次当前 provider/模型目录并附上摘要（用于确认自动故障转移的候选池）。

## 限制

- 如果**所有**已注册路线都同时额度耗尽/不可用，插件无法凭空造出可用模型；此时仍会把原始失败交回 DSH（这是诚实的结果，不会假装成功）。
- 自动发现会考虑所有已配置的 provider/模型（包括可能计费的），可用 `disabledProviders`、`preferredProviders` 或 `fallbackModels` 精确控制。
- 默认兜底 `defaultContextWindow` 是 1,000,000 的保守占位：真实上下文更小的模型若真的超窗，由 DSH 原生 overflow 压缩处理。
- 该插件只对 DSH 0.3.0-rc.2 的 `llm/stream`、`agent/request-error`、attachments、tools 接口编写并验证；DSH 升级后接口变化可能导致补丁不生效（状态文件里 `patches` 会反映）。
