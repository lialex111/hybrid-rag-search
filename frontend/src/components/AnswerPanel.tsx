import type { DoneEvent, Hit } from '../api'
import { renderMarkdown } from '../markdown'
import { SparkIcon } from './icons'

type AnswerPanelProps = {
  answer: string
  hits: Hit[]
  done: DoneEvent | null
  streaming: boolean
  activeId: string | null
  onHover: (id: string | null) => void
}

function formatCost(cost: number): string {
  return cost < 0.01 ? `$${cost.toFixed(5)}` : `$${cost.toFixed(3)}`
}

export function AnswerPanel({ answer, hits, done, streaming, activeId, onHover }: AnswerPanelProps) {
  const rankById = new Map(hits.map((hit) => [hit.id, hit.rank]))

  const renderCitation = (chunkId: string, key: string) => {
    const rank = rankById.get(chunkId)
    if (rank === undefined) {
      return null
    }
    return (
      <button
        key={key}
        type="button"
        className={`citation${activeId === chunkId ? ' is-active' : ''}`}
        aria-label={`Source ${rank}`}
        onMouseEnter={() => onHover(chunkId)}
        onMouseLeave={() => onHover(null)}
        onFocus={() => onHover(chunkId)}
        onBlur={() => onHover(null)}
        onClick={() =>
          document.getElementById(`hit-${chunkId}`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
        }
      >
        {rank}
      </button>
    )
  }

  const outputTokens = done?.usage.output_tokens
  const inputTokens = done?.usage.input_tokens

  return (
    <section className="panel answer-panel" aria-label="Answer" aria-busy={streaming}>
      <header className="panel-header">
        <h2>
          <SparkIcon /> Answer
        </h2>
        {streaming && <span className="live">Generating</span>}
      </header>

      <div className="markdown" aria-live="polite">
        {answer ? (
          renderMarkdown(answer, renderCitation)
        ) : streaming ? (
          <div className="thinking" aria-label="Waiting for the first token">
            <span />
            <span />
            <span />
          </div>
        ) : null}
        {streaming && answer && <span className="caret" aria-hidden="true" />}
      </div>

      {done && (
        <footer className="answer-meta">
          {inputTokens != null && outputTokens != null && (
            <span>
              {inputTokens.toLocaleString()} in · {outputTokens.toLocaleString()} out tokens
            </span>
          )}
          {done.timings_ms.first_token != null && (
            <span>First token {(done.timings_ms.first_token / 1000).toFixed(2)} s</span>
          )}
          <span>Total {(done.timings_ms.total / 1000).toFixed(2)} s</span>
          <span>{formatCost(done.cost_usd)} est.</span>
        </footer>
      )}
    </section>
  )
}
