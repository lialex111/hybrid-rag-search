import type { DoneEvent, SearchResponse } from '../api'
import type { SearchSettings } from './Controls'

type StepState = 'skipped' | 'pending' | 'done'

type Step = {
  key: string
  label: string
  state: StepState
  ms?: number
}

type PipelineStripProps = {
  settings: SearchSettings
  retrieval: SearchResponse | null
  done: DoneEvent | null
  busy: boolean
}

const MODE_LABELS = { bm25: 'BM25', vector: 'Vector search', hybrid: 'Hybrid + RRF' }

function formatMs(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`
}

export function PipelineStrip({ settings, retrieval, done, busy }: PipelineStripProps) {
  const timings = retrieval?.timings_ms ?? {}
  const stageState = (enabled: boolean, ms: number | undefined): StepState =>
    !enabled ? 'skipped' : ms !== undefined ? 'done' : 'pending'

  const answerMs =
    done && retrieval?.timings_ms.total !== undefined
      ? Math.max(0, done.timings_ms.total - retrieval.timings_ms.total)
      : undefined

  const steps: Step[] = [
    { key: 'rewrite', label: 'Rewrite', state: stageState(settings.rewrite, timings.rewrite), ms: timings.rewrite },
    { key: 'embed', label: 'Embed', state: stageState(settings.mode !== 'bm25', timings.embed), ms: timings.embed },
    {
      key: 'retrieve',
      label: MODE_LABELS[settings.mode],
      state: stageState(true, timings.retrieve),
      ms: timings.retrieve,
    },
    {
      key: 'rerank',
      label: 'Rerank',
      // The backend skips reranking when nothing was retrieved.
      state: retrieval && timings.rerank === undefined ? 'skipped' : stageState(settings.rerank, timings.rerank),
      ms: timings.rerank,
    },
    {
      key: 'answer',
      label: 'Answer',
      state: stageState(settings.answer, answerMs),
      ms: answerMs,
    },
  ]

  return (
    <ol className="pipeline" aria-label="Search pipeline">
      {steps.map((step) => (
        <li
          key={step.key}
          className={`pipeline-step is-${step.state}${busy && step.state === 'pending' ? ' is-running' : ''}`}
        >
          <span className="pipeline-dot" aria-hidden="true" />
          <span className="pipeline-label">{step.label}</span>
          <span className="pipeline-time">
            {step.state === 'done' && step.ms !== undefined
              ? formatMs(step.ms)
              : step.state === 'skipped'
                ? 'off'
                : busy
                  ? '…'
                  : '–'}
          </span>
        </li>
      ))}
    </ol>
  )
}
