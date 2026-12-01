import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { type BackupRow, hasSavedKey } from "@/lib/backup-rows"
import type { FallbackModelView } from "@/lib/api/settings"

export type BackupMode = "config" | "dashboard"

function keyStatus(row: BackupRow): string {
  if (row.api_key_env) {
    return row.key_set
      ? `Uses the server variable ${row.api_key_env}.`
      : `The server variable ${row.api_key_env} is not set. Mira skips this backup.`
  }
  if (row.api_key?.trim()) return "The new key is saved when you save."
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
  max: number
  error: string
}

/** Settings → Models → Backup models: up to `max` backup endpoints. */
export function BackupModelsEditor({
  mode,
  onModeChange,
  rows,
  onRowsChange,
  configRows,
  styleOptions,
  max,
  error,
}: Props) {
  const editable = mode === "dashboard"
  const shown: BackupRow[] = editable ? rows : configRows
  const update = (i: number, patch: Partial<BackupRow>) =>
    onRowsChange(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)))

  return (
    <div className="space-y-3">
      <label className="text-sm font-medium">Backup models</label>
      <p className="text-xs text-muted-foreground">
        When the primary model fails (outage, quota, bad key), Mira tries these
        endpoints in order. Up to {max}. Each one can be an OpenAI-compatible or
        Claude-compatible API. Enter its base URL, model and API key here. The
        key is saved on the server, sent only to that base URL, and never shown
        again. If you change the base URL, enter the key again.
      </p>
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
      {shown.map((f, i) => (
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
            onChange={(e) => update(i, { base_url: e.target.value })}
          />
          <Input
            aria-label={`Backup ${i + 1} model`}
            placeholder="Model, e.g. claude-sonnet-5-5"
            value={f.model}
            disabled={!editable}
            onChange={(e) => update(i, { model: e.target.value })}
          />
          {editable && !f.api_key_env && (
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
                update(i, { api_key: e.target.value, clear_key: false })
              }
            />
          )}
          <div className="flex items-center justify-between gap-2">
            <p className="text-xs text-muted-foreground">{keyStatus(f)}</p>
            {editable && f.api_key_env && (
              <Button
                size="sm"
                variant="ghost"
                onClick={() =>
                  update(i, {
                    api_key_env: "",
                    key_set: false,
                    key_source: "none",
                  })
                }
              >
                Enter a key instead
              </Button>
            )}
            {editable && !f.api_key_env && hasSavedKey(f) && (
              <Button
                size="sm"
                variant="ghost"
                onClick={() => update(i, { clear_key: true, api_key: "" })}
              >
                Remove saved key
              </Button>
            )}
          </div>
        </div>
      ))}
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
