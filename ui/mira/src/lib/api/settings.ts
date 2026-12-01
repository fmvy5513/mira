import { fetchJson, postJson, putJson } from "./http"

/** What the backup "Test connection" button reports. */
export type BackupTestResult = {
  ok: boolean
  result: string
  message: string
  latency_ms: number
  http_status: number | null
  // The field the endpoint named in its error, e.g. "param: temperature".
  detail?: string | null
}

/** What "List models" reports for one backup endpoint. */
export type BackupModelList = {
  ok: boolean
  result: string
  message: string
  http_status: number | null
  detail?: string | null
  models: string[]
}

export type IndexingTemperature = number | "omit"

export type FallbackModel = {
  model: string
  api_style: "chat" | "responses" | "anthropic"
  base_url: string
  api_key_env: string
  // Write-only: a key typed on the Models page. Blank keeps the saved key.
  api_key?: string
  // Remove the key saved for this base URL.
  clear_key?: boolean
}

export type FallbackModelView = FallbackModel & {
  key_set: boolean
  // "stored": typed on this page; "env": a server variable; "none": no key.
  key_source?: "stored" | "env" | "none"
  // The stored key's last four characters, e.g. "…abcd". Never the key.
  key_hint?: string
}
export type ApprovedEndpoint = {
  url: string
  api_key_env: string
  any_path?: boolean
}

// Model selection, cost estimate, and admin review-config overrides.
export const settingsApi = {
  getModels: () =>
    fetchJson<{
      indexing_model: string
      indexing_temperature: IndexingTemperature
      indexing_temperature_source: "dashboard" | "config"
      config_indexing_temperature: IndexingTemperature
      review_model: string
      security_model: string
      backend: string
      indexing_source: "dashboard" | "config"
      review_source: "dashboard" | "config"
      security_source: "dashboard" | "config"
      config_indexing_model: string
      config_review_model: string
      config_security_model: string
      indexing_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      review_options: { value: string; label: string; recommended?: boolean }[]
      security_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      review_thinking_mode: string
      thinking_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      api_style: string
      api_style_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      fallbacks?: FallbackModelView[]
      fallbacks_source?: "dashboard" | "config"
      config_fallbacks?: FallbackModelView[]
      fallback_api_style_options?: { value: string; label: string }[]
      max_fallbacks?: number
      approved_fallback_endpoints?: ApprovedEndpoint[]
      fallbacks_rev?: string
      fallback_keys_unreadable?: boolean
      fallbacks_probe_token?: string
    }>("/api/settings/models"),

  saveModels: (
    indexing_model: string,
    review_model: string,
    security_model: string,
    review_thinking_mode: string = "off",
    api_style: string = "chat",
    indexing_temperature?: IndexingTemperature | null,
    // undefined = leave unchanged, null = use mira.yaml, [] = no backups.
    fallbacks?: FallbackModel[] | null,
    // The backup revision the page loaded; a stale one is refused (409).
    fallbacks_rev?: string
  ) =>
    // fallbacks_rev: the revision this save committed (when backups were sent).
    putJson<{ ok: boolean; fallbacks_rev?: string }>("/api/settings/models", {
      indexing_model,
      review_model,
      security_model,
      review_thinking_mode,
      api_style,
      indexing_temperature,
      ...(fallbacks === undefined ? {} : { fallbacks, fallbacks_rev }),
    }),

  // Send a tiny prompt to one SAVED backup model; `token` names the list the
  // page shows (fallbacks_probe_token; a stale one is refused, 409).
  testFallback: (index: number, token: string) =>
    postJson<BackupTestResult>("/api/settings/models/test-fallback", {
      index,
      token,
    }),

  // Model ids a backup endpoint offers. The key is the one typed on the page,
  // else the key saved for this base URL (never sent to another URL).
  listFallbackModels: (req: {
    api_style: string
    base_url: string
    api_key?: string
    api_key_env?: string
    use_saved_key?: boolean
  }) =>
    postJson<BackupModelList>("/api/settings/models/list-fallback-models", req),

  getCostEstimate: () =>
    fetchJson<{
      estimated_usd: number
      input_tokens: number
      output_tokens: number
      model: string
      file_count: number
    }>("/api/indexing/estimate"),

  getGlobalSettings: () =>
    fetchJson<{
      overrides: {
        filter?: Record<string, number | boolean | string | string[]>
        review?: Record<string, number | boolean | string | string[]>
      }
      effective: Record<string, unknown>
    }>("/api/admin/settings"),

  saveGlobalSettings: (
    overrides: Record<
      string,
      Record<string, number | boolean | string | string[]>
    >
  ) => putJson<{ ok: boolean }>("/api/admin/settings", { overrides }),
}
