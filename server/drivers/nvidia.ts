import { z } from "zod";
import type { ModelCatalog, ProviderDriver } from "../contracts.ts";
import { createOpenAIChatRuntime } from "./openai-chat.ts";

const DEFAULT_URL = "https://api.nvidia.com/v1";
// Production text models: https://docs.nvidia.com/nim/custom-models
const DEFAULT_MODELS: ModelCatalog = {
  default: "nvidia/nemotron-3.1-8b",
  options: [
    { id: "nvidia/nemotron-3.1-8b", label: "Nemotron 3.1 8B", contextWindow: 131072 },
    { id: "nvidia/nemotron-3.1-70b", label: "Nemotron 3.1 70B", contextWindow: 131072 },
    { id: "nvidia/nemotron-3.5-8b", label: "Nemotron 3.5 8B", contextWindow: 131072 },
    { id: "nvidia/nemotron-3.5-70b", label: "Nemotron 3.5 70B", contextWindow: 131072 },
  ],
};
const configSchema = z.object({
  url: z.string().trim().url().default(DEFAULT_URL),
  model: z.string().trim().min(1).optional(),
  tools: z.boolean().optional(),
});
type NvidiaConfig = z.output<typeof configSchema>;

function decodeConfig(raw: unknown): NvidiaConfig {
  const config = configSchema.parse(raw ?? {});
  config.url = config.url.replace(/\/+$/, "");
  const url = new URL(config.url);
  if (url.protocol !== "https:" && !(url.protocol === "http:" &&
    ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname))) {
    throw new Error("NVIDIA requires HTTPS, except for a local test endpoint.");
  }
  return config;
}

const modelCard = z.object({
  id: z.string().trim().min(1),
  active: z.boolean().optional(),
  context_window: z.number().int().positive().optional(),
});
// /models also lists speech and safety models, which cannot answer a chat turn.
const NON_CHAT_MODELS = /^(?:whisper|distil-whisper|playai-tts|canopylabs\/orpheus|meta-llama\/llama-(?:guard|prompt-guard))/i;

export const NvidiaDriver: ProviderDriver<NvidiaConfig> = {
  driverKind: "nvidia",
  metadata: { displayName: "NVIDIA (API)", supportsMultipleInstances: true, access: "api" },
  models: DEFAULT_MODELS,
  install: {
    docsUrl: "https://docs.nvidia.com/nim/docs",
    settings: "connections",
    signInCommand: "Save a NVIDIA API key in Settings → AI → Providers, or set NVIDIA_API_KEY on the server.",
  },
  decodeConfig,
  defaultConfig: () => decodeConfig({}),
  async create(input) {
    const { config } = input;
    // A custom host must bring its own credential; the workspace key goes only to its configured endpoint.
    const apiKey = (input.environment.NVIDIA_API_KEY ??
      (config.url === DEFAULT_URL ? process.env.NVIDIA_API_KEY : undefined) ?? "").trim();
    const known = new Map(DEFAULT_MODELS.options.map(option => [option.id, option]));
    const withConfiguredModel = (options: ModelCatalog["options"]): ModelCatalog => {
      const preferred = config.model ?? DEFAULT_MODELS.default;
      if (config.model && !options.some(option => option.id === config.model)) {
        options = [{ id: config.model, label: config.model }, ...options];
      }
      return { default: options.some(option => option.id === preferred) ? preferred : options[0].id, options };
    };
    let catalog = withConfiguredModel(DEFAULT_MODELS.options);
    const refreshModels = async () => {
      if (!apiKey) return;
      try {
        const response = await fetch(`${config.url}/models`, {
          headers: { authorization: `Bearer ${apiKey}` }, redirect: "error",
          signal: AbortSignal.timeout(8_000),
        });
        if (!response.ok) return;
        const rows = z.object({ data: z.array(z.unknown()) }).parse(await response.json()).data;
        const options: ModelCatalog["options"] = [];
        const seen = new Set<string>();
        for (const row of rows) {
          const parsed = modelCard.safeParse(row);
          if (!parsed.success || parsed.data.active === false || NON_CHAT_MODELS.test(parsed.data.id) || seen.has(parsed.data.id)) continue;
          const { id, context_window } = parsed.data;
          seen.add(id);
          options.push({ ...(known.get(id) ?? { id, label: id }), ...(context_window ? { contextWindow: context_window } : {}) });
        }
        if (options.length) catalog = withConfiguredModel(options);
      } catch {}
    };
    if (apiKey) void refreshModels();
    return createOpenAIChatRuntime({
      input, driverKind: "nvidia", apiKey, apiUrl: config.url,
      tools: config.tools, models: () => catalog, refreshModels, reasoning: true,
      reasoningReplayField: "reasoning", computerUse: true, imageInput: () => false,
      requestBody: (model, messages, stream) => ({ model, messages, stream }),
      httpErrorLabel: "NVIDIA",
      missingKeyError: "Save a NVIDIA API key in Settings → AI → Providers, or set NVIDIA_API_KEY.",
      unavailableReason: "No NVIDIA API key — open Settings → AI → Providers.",
      timeoutMs: 180_000, billing: "metered", includeUsageInCompleted: true,
      nativeLog: {
        source: "nvidia.chat.completions",
        outgoing: (_turn, messages, model) => ({ model, messageCount: messages.length }),
        incoming: ({ text, reasoning, usage }) => ({ textLength: text.length, reasoningLength: reasoning.length, usage }),
      },
    });
  },
};