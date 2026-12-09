import type { RetrievalMode, SourceSummary } from '../api'
import { SOURCE_LABELS } from '../labels'

export type SearchSettings = {
  mode: RetrievalMode
  rerank: boolean
  rewrite: boolean
  answer: boolean
  source: string
}

const MODES: { value: RetrievalMode; label: string; hint: string }[] = [
  { value: 'bm25', label: 'BM25', hint: 'Keyword search' },
  { value: 'vector', label: 'Vector', hint: 'Embedding similarity' },
  { value: 'hybrid', label: 'Hybrid', hint: 'BM25 + vector, fused with RRF' },
]

const TOGGLES: { key: 'rewrite' | 'rerank' | 'answer'; label: string; hint: string }[] = [
  { key: 'rewrite', label: 'Rewrite query', hint: 'An LLM turns the question into a standalone search query' },
  { key: 'rerank', label: 'Rerank', hint: 'Cohere Rerank reorders the top 50 candidates' },
  { key: 'answer', label: 'Answer', hint: 'Generate a cited answer from the top results' },
]

type ControlsProps = {
  settings: SearchSettings
  sources: SourceSummary[]
  disabled: boolean
  onChange: (settings: SearchSettings) => void
}

export function Controls({ settings, sources, disabled, onChange }: ControlsProps) {
  return (
    <div className="controls">
      <div className="segmented" role="group" aria-label="Retrieval mode">
        {MODES.map((mode) => (
          <button
            key={mode.value}
            type="button"
            title={mode.hint}
            aria-pressed={settings.mode === mode.value}
            disabled={disabled}
            onClick={() => onChange({ ...settings, mode: mode.value })}
          >
            {mode.label}
          </button>
        ))}
      </div>

      <div className="toggles">
        {TOGGLES.map((toggle) => (
          <button
            key={toggle.key}
            type="button"
            role="switch"
            className="toggle"
            title={toggle.hint}
            aria-checked={settings[toggle.key]}
            disabled={disabled}
            onClick={() => onChange({ ...settings, [toggle.key]: !settings[toggle.key] })}
          >
            <span className="toggle-track" aria-hidden="true">
              <span className="toggle-thumb" />
            </span>
            {toggle.label}
          </button>
        ))}
      </div>

      <label className="source-select">
        <span className="visually-hidden">Documentation source</span>
        <select
          value={settings.source}
          disabled={disabled}
          onChange={(event) => onChange({ ...settings, source: event.target.value })}
        >
          <option value="">All sources</option>
          {sources.map((source) => (
            <option key={`${source.source}-${source.version}`} value={source.source}>
              {SOURCE_LABELS[source.source] ?? source.source} {source.version}
            </option>
          ))}
        </select>
      </label>
    </div>
  )
}
