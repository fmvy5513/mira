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
