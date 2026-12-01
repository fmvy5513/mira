import type { FallbackModel, FallbackModelView } from "@/lib/api/settings"

/** A backup row while it is edited on the Models page. */
export type BackupRow = FallbackModelView & {
  // A key typed in this session. Never filled from the server.
  api_key?: string
  // Remove the key saved for this base URL on the next save.
  clear_key?: boolean
  // The base URL the saved key belongs to, as loaded.
  saved_base_url?: string
  // How the key is given: typed on this page, or a server variable.
  // Unset: a server variable when the row names one.
  key_mode?: "typed" | "env"
}

/** Whether the row reads its key from a server variable. */
export function usesServerVariable(row: BackupRow): boolean {
  return row.key_mode ? row.key_mode === "env" : Boolean(row.api_key_env)
}

/** Give each loaded row the base URL its saved key belongs to. */
export function withSavedUrl(rows: FallbackModelView[]): BackupRow[] {
  return rows.map((r) => ({ ...r, saved_base_url: r.base_url }))
}

/**
 * The base URL as the server keys a saved key: lower-case scheme and host,
 * default port dropped, path kept exactly as typed without a trailing slash.
 * Rows with the same value share one key. Mirrors `normalize_endpoint` on the
 * server, so it does not use `new URL()`: that re-encodes the path and the
 * host, and would merge base URLs the server keeps apart. A URL it cannot
 * read is its own key.
 */
export function endpointKey(url: string): string {
  // urlsplit drops tab, CR and LF anywhere in the URL.
  const raw = url.trim().replace(/[\t\r\n]/g, "")
  const m = /^([a-z][a-z0-9+.-]*):\/\/([^/?#]*)([^?#]*)$/i.exec(raw)
  if (!m) return raw
  const scheme = m[1].toLowerCase()
  const authority = m[2].slice(m[2].lastIndexOf("@") + 1)
  const hp = /^(\[[^\]]*\]|[^:]*)(?::(\d*))?$/.exec(authority)
  if (!hp || !hp[1]) return raw
  // urlsplit lower-cases the host but keeps an IPv6 zone id (after "%").
  const zone = hp[1].indexOf("%")
  const host =
    zone < 0
      ? hp[1].toLowerCase()
      : hp[1].slice(0, zone).toLowerCase() + hp[1].slice(zone)
  const port = hp[2] ? Number(hp[2]) : null
  const fallback = scheme === "https" ? 443 : 80
  const origin =
    `${scheme}://${host}` + (port && port !== fallback ? `:${port}` : "")
  return origin + m[3].replace(/\/+$/, "")
}

/** Whether a saved key will still be used for this row after a save. */
export function hasSavedKey(row: BackupRow): boolean {
  return (
    !usesServerVariable(row) &&
    row.key_source === "stored" &&
    !row.clear_key &&
    row.base_url.trim() === (row.saved_base_url ?? row.base_url).trim()
  )
}

/**
 * The backup list a save sends, or the first problem to show. A typed key is
 * sent only when entered; a blank one keeps the saved key.
 */
export function backupPayload(
  rows: BackupRow[]
): { rows: FallbackModel[] } | { error: string } {
  const noVar = rows.findIndex(
    (f) => usesServerVariable(f) && !f.api_key_env.trim()
  )
  if (noVar >= 0) {
    return {
      error: `Backup ${noVar + 1}: enter the server variable name, or enter a key instead.`,
    }
  }
  const payload = rows.map((f) => {
    const env = usesServerVariable(f)
    const key = env ? "" : (f.api_key ?? "").trim()
    const row: FallbackModel = {
      model: f.model.trim(),
      api_style: f.api_style,
      base_url: f.base_url.trim(),
      api_key_env: env ? f.api_key_env.trim() : "",
    }
    if (key) row.api_key = key
    else if (f.clear_key && !env) row.clear_key = true
    return row
  })
  const bad = payload.findIndex((f) => !f.model || !f.base_url)
  if (bad >= 0) {
    return {
      error: `Backup ${bad + 1}: enter a model and a base URL, or remove it.`,
    }
  }
  const badKey = payload.findIndex(
    (f) => f.api_key !== undefined && /[^\x21-\x7e]/.test(f.api_key)
  )
  if (badKey >= 0) {
    return {
      error: `Backup ${badKey + 1}: the API key must be printable characters with no spaces.`,
    }
  }
  return { rows: payload }
}

/** What "List models" sends for one row. */
export type ListModelsRequest = {
  api_style: string
  base_url: string
  api_key: string
  api_key_env: string
  use_saved_key: boolean
}

/**
 * The "List models" request for row `i`, with the key the row would use
 * after a save: a save applies a typed key, or a key removal, to every
 * backup with the same base URL, so the list does too.
 */
export function listRequest(rows: BackupRow[], i: number): ListModelsRequest {
  const row = rows[i]
  const base = { api_style: row.api_style, base_url: row.base_url }
  if (usesServerVariable(row)) {
    return {
      ...base,
      api_key: "",
      api_key_env: row.api_key_env,
      use_saved_key: false,
    }
  }
  const same = rows.filter(
    (r) =>
      !usesServerVariable(r) &&
      endpointKey(r.base_url) === endpointKey(row.base_url)
  )
  const typed =
    (row.api_key ?? "").trim() ||
    (same.find((r) => (r.api_key ?? "").trim())?.api_key ?? "").trim()
  return {
    ...base,
    api_key: typed,
    api_key_env: "",
    use_saved_key: !same.some((r) => r.clear_key),
  }
}

/**
 * Identifies the endpoint AND the credential a model list was read with: a
 * new key, key source or removal gives a new identity, so a list read with
 * another key is never shown (or published by a late answer).
 */
export function listIdentity(req: ListModelsRequest): string {
  let h = 0
  for (const c of req.api_key) h = (Math.imul(h, 31) + c.charCodeAt(0)) | 0
  return [
    req.api_style,
    endpointKey(req.base_url),
    req.api_key_env.trim(),
    req.use_saved_key ? "saved" : "nosaved",
    req.api_key ? `k${req.api_key.length}:${h}` : "nokey",
  ].join("|")
}
