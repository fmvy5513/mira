import type { FallbackModelView } from "@/lib/api/settings"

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
 * The base URL as the server keys a saved key: origin plus path, no trailing
 * slash, default port dropped. Rows with the same value share one key.
 * Mirrors `normalize_endpoint` on the server; an unparsable URL is its own key.
 */
export function endpointKey(url: string): string {
  const raw = url.trim()
  try {
    const u = new URL(raw)
    return `${u.protocol}//${u.host}${u.pathname.replace(/\/+$/, "")}`
  } catch {
    return raw
  }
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
