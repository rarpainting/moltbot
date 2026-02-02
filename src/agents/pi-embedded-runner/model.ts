import type { Api, Model } from "@mariozechner/pi-ai";
import type { OpenClawConfig } from "../../config/config.js";
import type { ModelDefinitionConfig } from "../../config/types.js";
import { resolveOpenClawAgentDir } from "../agent-paths.js";
import { DEFAULT_CONTEXT_TOKENS } from "../defaults.js";
import { normalizeModelCompat } from "../model-compat.js";
import { normalizeProviderId } from "../model-selection.js";
import {
  discoverAuthStorage,
  discoverModels,
  type AuthStorage,
  type ModelRegistry,
} from "../pi-model-discovery.js";

type InlineModelEntry = ModelDefinitionConfig & { provider: string; baseUrl?: string };
type InlineProviderConfig = {
  baseUrl?: string;
  api?: ModelDefinitionConfig["api"];
  headers?: Record<string, string>;
  authHeader?: boolean;
  models?: ModelDefinitionConfig[];
};

/**
 * Build effective headers for a model, merging provider-level headers and
 * handling `authHeader: false` (suppresses the SDK's automatic
 * `Authorization: Bearer` header by setting it to empty string).
 */
function buildEffectiveHeaders(
  providerHeaders?: Record<string, string>,
  modelHeaders?: Record<string, string>,
  authHeader?: boolean,
): Record<string, string> | undefined {
  const merged: Record<string, string> = {
    ...providerHeaders,
    ...modelHeaders,
  };
  if (authHeader === false) {
    merged["Authorization"] = "";
  }
  return Object.keys(merged).length > 0 ? merged : undefined;
}

export function buildInlineProviderModels(
  providers: Record<string, InlineProviderConfig>,
): InlineModelEntry[] {
  return Object.entries(providers).flatMap(([providerId, entry]) => {
    const trimmed = providerId.trim();
    if (!trimmed) {
      return [];
    }
    return (entry?.models ?? []).map((model) => {
      const headers = buildEffectiveHeaders(entry?.headers, model.headers, entry?.authHeader);
      return {
        ...model,
        provider: trimmed,
        baseUrl: entry?.baseUrl,
        api: model.api ?? entry?.api,
        ...(headers ? { headers } : {}),
      };
    });
  });
}

export function buildModelAliasLines(cfg?: OpenClawConfig) {
  const models = cfg?.agents?.defaults?.models ?? {};
  const entries: Array<{ alias: string; model: string }> = [];
  for (const [keyRaw, entryRaw] of Object.entries(models)) {
    const model = String(keyRaw ?? "").trim();
    if (!model) {
      continue;
    }
    const alias = String((entryRaw as { alias?: string } | undefined)?.alias ?? "").trim();
    if (!alias) {
      continue;
    }
    entries.push({ alias, model });
  }
  return entries
    .toSorted((a, b) => a.alias.localeCompare(b.alias))
    .map((entry) => `- ${entry.alias}: ${entry.model}`);
}

export function resolveModel(
  provider: string,
  modelId: string,
  agentDir?: string,
  cfg?: OpenClawConfig,
): {
  model?: Model<Api>;
  error?: string;
  authStorage: AuthStorage;
  modelRegistry: ModelRegistry;
} {
  const resolvedAgentDir = agentDir ?? resolveOpenClawAgentDir();
  const authStorage = discoverAuthStorage(resolvedAgentDir);
  const modelRegistry = discoverModels(authStorage, resolvedAgentDir);
  const providers = cfg?.models?.providers ?? {};
  const model = modelRegistry.find(provider, modelId) as Model<Api> | null;
  if (!model) {
    const inlineModels = buildInlineProviderModels(providers);
    const normalizedProvider = normalizeProviderId(provider);
    const inlineMatch = inlineModels.find(
      (entry) => normalizeProviderId(entry.provider) === normalizedProvider && entry.id === modelId,
    );
    if (inlineMatch) {
      const normalized = normalizeModelCompat(inlineMatch as Model<Api>);
      return {
        model: normalized,
        authStorage,
        modelRegistry,
      };
    }
    const providerCfg = providers[provider];
    if (providerCfg || modelId.startsWith("mock-")) {
      const headers = providerCfg
        ? buildEffectiveHeaders(providerCfg.headers, undefined, providerCfg.authHeader)
        : undefined;
      const fallbackModel: Model<Api> = normalizeModelCompat({
        id: modelId,
        name: modelId,
        api: providerCfg?.api ?? "openai-responses",
        provider,
        baseUrl: providerCfg?.baseUrl,
        reasoning: false,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: providerCfg?.models?.[0]?.contextWindow ?? DEFAULT_CONTEXT_TOKENS,
        maxTokens: providerCfg?.models?.[0]?.maxTokens ?? DEFAULT_CONTEXT_TOKENS,
        ...(headers ? { headers } : {}),
      } as Model<Api>);
      return { model: fallbackModel, authStorage, modelRegistry };
    }
    return {
      error: `Unknown model: ${provider}/${modelId}`,
      authStorage,
      modelRegistry,
    };
  }
  // Apply provider-level custom headers and authHeader: false to registry-resolved models.
  // pi-coding-agent's parseModels only handles authHeader: true; the Anthropic SDK
  // auto-adds both x-api-key and Authorization headers, so we must actively suppress
  // the latter when authHeader is explicitly false.
  const providerCfg = providers[provider];
  const providerHeaders = buildEffectiveHeaders(
    providerCfg?.headers,
    undefined,
    providerCfg?.authHeader,
  );
  if (providerHeaders) {
    model.headers = { ...model.headers, ...providerHeaders };
  }
  return { model: normalizeModelCompat(model), authStorage, modelRegistry };
}
