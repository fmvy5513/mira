import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import {
  type BackupRow,
  endpointKey,
  hasSavedKey,
  listIdentity,
  type ListModelsRequest,
  listRequest,
  usesServerVariable,
} from "@/lib/backup-rows"
import { describeApiError } from "@/lib/api/http"
import type {
  ApprovedEndpoint,
  BackupModelList,
  BackupTestResult,
  FallbackModelView,
} from "@/lib/api/settings"

export type BackupMode = "config" | "dashboard"

/** How the key of one base URL is recovered while saved keys are unreadable. */
type Recovery = {
  // 1-based number of the first backup that uses this base URL.
  first: number
  choice: "key" | "none" | null
  // 1-based number of the backup that holds the typed key, if any.
  keyRow: number | null
}

function keyStatus(
  row: BackupRow,
  recovery: Recovery | null,
  number: number
): string {
  if (usesServerVariable(row)) {
    const name = row.api_key_env.trim()
    if (!name)
      return "Enter the name of the server variable that holds the key."
    if (row.key_source !== "env") return `Uses the server variable ${name}.`
    return row.key_set
      ? `Uses the server variable ${name}.`
      : `The server variable ${name} is not set. Mira skips this backup.`
  }
  if (row.api_key?.trim()) return "The new key is saved when you save."
  if (recovery) {
    if (recovery.choice === "key") {
      return `Uses the key entered on Backup ${recovery.keyRow}, which has the same base URL.`
    }
    if (recovery.choice === "none") return "Mira sends this base URL no key."
    return recovery.first === number
      ? "Enter the key again, or choose Use no key."
      : `Same base URL as Backup ${recovery.first}: choose its key there.`
  }
  if (hasSavedKey(row)) {
    return `A key is saved${row.key_hint ? ` (${row.key_hint})` : ""}. Leave the field blank to keep it.`
  }
  if (row.key_source === "stored" && !row.clear_key) {
    return "The saved key belongs to the old base URL. Enter the key again."
  }
  if (row.clear_key) return "The saved key is removed when you save."
  return "No key. Mira sends the request without a key."
}

type Props = {
  mode: BackupMode
  onModeChange: (mode: BackupMode) => void
  rows: BackupRow[]
  onRowsChange: (rows: BackupRow[]) => void
  configRows: FallbackModelView[]
  styleOptions: { value: string; label: string }[]
  approved: ApprovedEndpoint[]
  keysUnreadable: boolean
  max: number
  error: string
  // True when the page shows what is saved (no unsaved backup edits).
  canTest: boolean
  // The saved list revision the tests run against.
  testKey: string
  onTest: (index: number) => Promise<BackupTestResult>
  // Ask the endpoint which models it offers, with the key on the page.
  onListModels: (req: ListModelsRequest) => Promise<BackupModelList>
}

type ListState =
  { busy: true } | { busy: false; models: string[]; text: string; ok: boolean }

// A list belongs to the row, endpoint and key it was read with, and to the
// saved list revision: a new base URL, API style, key or saved key needs a
// new list.
const listKey = (i: number, rows: BackupRow[], saved: string) =>
  rows[i] ? `${saved}|${i}|${listIdentity(listRequest(rows, i))}` : ""

type TestState = { busy: true } | { busy: false; ok: boolean; text: string }

function describeTest(r: BackupTestResult): string {
  const status = r.http_status
    ? ` (HTTP ${r.http_status}${r.detail ? `, ${r.detail}` : ""})`
    : ""
  const time = r.ok ? ` ${(r.latency_ms / 1000).toFixed(1)} s.` : ""
  return `${r.message}${status}${time}`
}

/** Settings → Models → Backup models: up to `max` backup endpoints. */
export function BackupModelsEditor({
  mode,
  onModeChange,
  rows,
  onRowsChange,
  configRows,
  styleOptions,
  approved,
  keysUnreadable,
  max,
  error,
  canTest,
  testKey,
  onTest,
  onListModels,
}: Props) {
  const [lists, setLists] = useState<Record<string, ListState>>({})
  // Rows whose model is typed although a list was read ("Type the name").
  const [typing, setTyping] = useState<Record<string, boolean>>({})
  const runList = async (i: number) => {
    const id = listKey(i, rows, testKey)
    setLists((l) => ({ ...l, [id]: { busy: true } }))
    let next: ListState
    try {
      const r = await onListModels(listRequest(rows, i))
      const status = r.http_status
        ? ` (HTTP ${r.http_status}${r.detail ? `, ${r.detail}` : ""})`
        : ""
      next = {
        busy: false,
        ok: r.ok,
        models: r.models,
        text: r.ok
          ? `${r.models.length} models found. Choose one.`
          : `${r.message}${status}`,
      }
      if (r.ok) setTyping((t) => ({ ...t, [id]: false }))
    } catch (err) {
      next = { busy: false, ok: false, models: [], text: describeApiError(err) }
    }
    setLists((l) => ({ ...l, [id]: next }))
  }

  // Results are kept per saved list revision: an old result is not shown
  // for a list saved since.
  const [results, setResults] = useState<Record<string, TestState>>({})
  const testState = (i: number): TestState | undefined =>
    canTest ? results[`${testKey}:${i}`] : undefined
  const runTest = async (i: number) => {
    const id = `${testKey}:${i}`
    setResults((t) => ({ ...t, [id]: { busy: true } }))
    let next: TestState
    try {
      const r = await onTest(i)
      next = { busy: false, ok: r.ok, text: describeTest(r) }
    } catch (err) {
      next = { busy: false, ok: false, text: describeApiError(err) }
    }
    setResults((t) => ({ ...t, [id]: next }))
  }

  const editable = mode === "dashboard"
  const shown: BackupRow[] = editable ? rows : configRows
  const update = (i: number, patch: Partial<BackupRow>) =>
    onRowsChange(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)))

  // While the saved keys cannot be read, the server needs one choice per base
  // URL (backups with one base URL share one key): a new key or no key.
  const recovering = editable && keysUnreadable
  const recoveries = new Map<string, Recovery>()
  if (recovering) {
    rows.forEach((r, i) => {
      if (usesServerVariable(r)) return
      const k = endpointKey(r.base_url)
      const rec: Recovery = recoveries.get(k) ?? {
        first: i + 1,
        choice: null,
        keyRow: null,
      }
      if (r.api_key?.trim()) {
        rec.choice = "key"
        rec.keyRow ??= i + 1
      } else if (r.clear_key && rec.choice === null) rec.choice = "none"
      recoveries.set(k, rec)
    })
  }
  const recoveryOf = (r: BackupRow) =>
    recovering && !usesServerVariable(r)
      ? (recoveries.get(endpointKey(r.base_url)) ?? null)
      : null
  // Apply a key choice to every backup that shares this base URL.
  const chooseForUrl = (i: number, patch: Partial<BackupRow>) => {
    const k = endpointKey(rows[i].base_url)
    onRowsChange(
      rows.map((r, j) =>
        j === i
          ? { ...r, ...patch }
          : !usesServerVariable(r) && endpointKey(r.base_url) === k
            ? { ...r, api_key: "", clear_key: patch.clear_key === true }
            : r
      )
    )
  }

  return (
    <div className="space-y-3">
      <label className="text-sm font-medium">Backup models</label>
      <p className="text-xs text-muted-foreground">
        When the primary model fails (outage, quota, bad key), Mira tries these
        endpoints in order. Up to {max}. Each one can be an OpenAI-compatible or
        Claude-compatible API. Enter its base URL, model and API key here. The
        key is saved encrypted on the server, sent only to that base URL over
        https, and never shown again. If you change the base URL, enter the key
        again.
      </p>
      {recovering && recoveries.size > 0 && (
        <p role="alert" className="text-sm text-destructive">
          The saved API keys cannot be read with this server&apos;s secret. Mira
          sends these backups no key. Restore the secret and reload, or, for
          each base URL below, enter its key again or choose Use no key, then
          save. Backups with one base URL share one key.
        </p>
      )}
      <Select value={mode} onValueChange={(v) => onModeChange(v as BackupMode)}>
        <SelectTrigger>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="config">
            Use mira.yaml ({configRows.length} configured)
          </SelectItem>
          <SelectItem value="dashboard">Set here</SelectItem>
        </SelectContent>
      </Select>
      {shown.map((f, i) => {
        const envMode = usesServerVariable(f)
        const recovery = editable ? recoveryOf(f) : null
        const test = testState(i)
        // Configuration mode shows mira.yaml, not the dashboard draft.
        const lkey = editable ? listKey(i, rows, testKey) : ""
        const list = editable ? lists[lkey] : undefined
        const picker =
          list && !list.busy && list.ok && !typing[lkey] ? list.models : null
        return (
          <div key={i} className="space-y-2 rounded-md border p-3 text-sm">
            <div className="flex items-center justify-between">
              <span className="font-medium">Backup {i + 1}</span>
              {editable && (
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => onRowsChange(rows.filter((_, j) => j !== i))}
                >
                  Remove
                </Button>
              )}
            </div>
            <Select
              value={f.api_style}
              disabled={!editable}
              onValueChange={(v) =>
                update(i, { api_style: v as FallbackModelView["api_style"] })
              }
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {styleOptions.map((opt) => (
                  <SelectItem key={opt.value} value={opt.value}>
                    {opt.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Input
              aria-label={`Backup ${i + 1} base URL`}
              placeholder="Base URL, e.g. https://api.anthropic.com"
              value={f.base_url}
              disabled={!editable}
              // A key typed for one URL is never sent to another: changing
              // the URL drops the draft key and any pending removal.
              onChange={(e) =>
                update(i, {
                  base_url: e.target.value,
                  api_key: "",
                  clear_key: false,
                })
              }
            />
            {picker ? (
              <Select
                value={f.model}
                onValueChange={(v) => update(i, { model: v })}
              >
                <SelectTrigger aria-label={`Backup ${i + 1} model`}>
                  <SelectValue placeholder="Choose a model" />
                </SelectTrigger>
                <SelectContent className="max-h-80">
                  {f.model && !picker.includes(f.model) && (
                    <SelectItem value={f.model}>
                      {f.model} (not in the list)
                    </SelectItem>
                  )}
                  {picker.map((m) => (
                    <SelectItem key={m} value={m}>
                      {m}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            ) : (
              <Input
                aria-label={`Backup ${i + 1} model`}
                placeholder="Model, e.g. claude-sonnet-5-5"
                value={f.model}
                disabled={!editable}
                onChange={(e) => update(i, { model: e.target.value })}
              />
            )}
            {editable && (
              <div className="flex items-center gap-2">
                <Button
                  size="sm"
                  variant="outline"
                  disabled={!f.base_url.trim() || list?.busy === true}
                  onClick={() => runList(i)}
                >
                  {list?.busy
                    ? "Reading…"
                    : picker
                      ? "Read the list again"
                      : "List models"}
                </Button>
                {list && !list.busy && list.ok && (
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() =>
                      setTyping((t) => ({ ...t, [lkey]: !t[lkey] }))
                    }
                  >
                    {picker ? "Type the name" : "Choose from the list"}
                  </Button>
                )}
                <p
                  role="status"
                  className={
                    list && !list.busy && !list.ok
                      ? "text-xs text-destructive"
                      : "text-xs text-muted-foreground"
                  }
                >
                  {list && !list.busy ? list.text : ""}
                </p>
              </div>
            )}
            {editable && !envMode && (
              <Input
                type="password"
                autoComplete="new-password"
                aria-label={`Backup ${i + 1} API key`}
                placeholder={
                  hasSavedKey(f)
                    ? "API key (leave blank to keep the saved key)"
                    : "API key (leave blank if the endpoint needs none)"
                }
                value={f.api_key ?? ""}
                onChange={(e) =>
                  recovery
                    ? chooseForUrl(i, {
                        api_key: e.target.value,
                        clear_key: false,
                      })
                    : update(i, { api_key: e.target.value, clear_key: false })
                }
              />
            )}
            {editable && envMode && (
              <Input
                aria-label={`Backup ${i + 1} server variable`}
                placeholder="Server variable name, e.g. MIRA_FALLBACK_1_KEY"
                value={f.api_key_env}
                onChange={(e) =>
                  update(i, { api_key_env: e.target.value, key_source: "none" })
                }
              />
            )}
            <div className="flex items-center justify-between gap-2">
              <p className="text-xs text-muted-foreground">
                {keyStatus(f, recovery, i + 1)}
              </p>
              {editable && envMode && (
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() =>
                    update(i, {
                      key_mode: "typed",
                      api_key_env: "",
                      key_set: false,
                      key_source: "none",
                    })
                  }
                >
                  Enter a key instead
                </Button>
              )}
              {editable && !envMode && (
                <div className="flex gap-1">
                  {recovery &&
                    recovery.first === i + 1 &&
                    recovery.choice !== "none" && (
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() =>
                          chooseForUrl(i, { clear_key: true, api_key: "" })
                        }
                      >
                        Use no key
                      </Button>
                    )}
                  {hasSavedKey(f) && (
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() =>
                        update(i, { clear_key: true, api_key: "" })
                      }
                    >
                      Remove saved key
                    </Button>
                  )}
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() =>
                      update(i, {
                        key_mode: "env",
                        api_key: "",
                        clear_key: false,
                      })
                    }
                  >
                    Use a server variable
                  </Button>
                </div>
              )}
            </div>
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="outline"
                disabled={!canTest || test?.busy === true}
                onClick={() => runTest(i)}
              >
                {test?.busy ? "Testing…" : "Test connection"}
              </Button>
              <p
                role="status"
                className={
                  test && !test.busy && !test.ok
                    ? "text-xs text-destructive"
                    : "text-xs text-muted-foreground"
                }
              >
                {!canTest
                  ? "Save first, then test."
                  : test && !test.busy
                    ? test.text
                    : ""}
              </p>
            </div>
            {editable && envMode && approved.length > 0 && (
              <p className="text-xs text-muted-foreground">
                The server approves these pairs:{" "}
                {approved
                  .map((a) => `${a.url} = ${a.api_key_env || "(no key)"}`)
                  .join("; ")}
                .
              </p>
            )}
          </div>
        )
      })}
      {editable && rows.length < max && (
        <Button
          size="sm"
          variant="outline"
          onClick={() =>
            onRowsChange([
              ...rows,
              {
                model: "",
                api_style: "chat",
                base_url: "",
                api_key_env: "",
                key_set: false,
                key_source: "none",
                key_mode: "typed",
              },
            ])
          }
        >
          Add backup model
        </Button>
      )}
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
    </div>
  )
}
