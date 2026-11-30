import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import type { ApprovedEndpoint, FallbackModelView } from "@/lib/api/settings"

export type BackupMode = "config" | "dashboard"

type Props = {
  mode: BackupMode
  onModeChange: (mode: BackupMode) => void
  rows: FallbackModelView[]
  onRowsChange: (rows: FallbackModelView[]) => void
  configRows: FallbackModelView[]
  styleOptions: { value: string; label: string }[]
  max: number
  approved: ApprovedEndpoint[]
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
  approved,
  error,
}: Props) {
  const editable = mode === "dashboard"
  const shown = editable ? rows : configRows
  const update = (i: number, patch: Partial<FallbackModelView>) =>
    onRowsChange(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)))

  return (
    <div className="space-y-3">
      <label className="text-sm font-medium">Backup models</label>
      <p className="text-xs text-muted-foreground">
        When the primary model fails (outage, quota, bad key), Mira tries these
        endpoints in order. Up to {max}. Each backup reads its API key from an
        environment variable on the server, for example{" "}
        <code className="text-xs">MIRA_FALLBACK_1_KEY</code>. You never enter
        the key itself here. The server allows only the endpoints listed in
        mira.yaml or in <code className="text-xs">MIRA_FALLBACK_ENDPOINTS</code>
        , each with the one key variable it was approved with.
      </p>
      {editable && (
        <div className="text-xs text-muted-foreground">
          {approved.length === 0 ? (
            "No endpoints are approved on the server yet."
          ) : (
            <>
              Approved endpoints:
              <ul className="mt-1 list-disc pl-5">
                {approved.map((a) => (
                  <li key={`${a.url}=${a.api_key_env}`}>
                    <code className="text-xs">
                      {a.any_path ? `${a.url}/…` : a.url}
                    </code>
                    {a.api_key_env ? (
                      <>
                        {" "}
                        with <code className="text-xs">{a.api_key_env}</code>
                      </>
                    ) : (
                      " with no key"
                    )}
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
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
          <Input
            aria-label={`Backup ${i + 1} key variable`}
            placeholder="Key variable, e.g. MIRA_FALLBACK_1_KEY"
            value={f.api_key_env}
            disabled={!editable}
            onChange={(e) =>
              update(i, {
                api_key_env: e.target.value.toUpperCase(),
                key_set: false,
              })
            }
          />
          <p className="text-xs text-muted-foreground">
            {!f.api_key_env
              ? "No key variable. Mira sends the request without a key."
              : f.key_set
                ? `${f.api_key_env} is set on the server.`
                : `${f.api_key_env} is not set on the server, or not saved yet. Mira skips this backup until the variable is set.`}
          </p>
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
                api_key_env: `MIRA_FALLBACK_${rows.length + 1}_KEY`,
                key_set: false,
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
