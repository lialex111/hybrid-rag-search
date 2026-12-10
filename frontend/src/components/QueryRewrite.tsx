import type { SearchResponse } from '../api'
import { RewriteIcon } from './icons'

type QueryRewriteProps = {
  query: string
  retrieval: SearchResponse | null
  busy: boolean
}

// The backend reports a failed rewrite only as a warning and falls back to
// the original query (see retrieval/pipeline.py).
const REWRITE_FAILED_PREFIX = 'Query rewriting failed'

export function QueryRewrite({ query, retrieval, busy }: QueryRewriteProps) {
  if (!retrieval && !busy) {
    return null
  }

  const failed = retrieval?.warnings.some((warning) => warning.startsWith(REWRITE_FAILED_PREFIX)) ?? false
  const rewritten = retrieval?.retrieval_query
  const changed = rewritten !== undefined && rewritten.trim() !== query.trim()

  let status: { label: string; tone: string }
  if (!retrieval) {
    status = { label: 'Rewriting', tone: 'is-running' }
  } else if (failed) {
    status = { label: 'Failed · original used', tone: 'is-failed' }
  } else if (changed) {
    status = { label: 'Rewritten', tone: 'is-changed' }
  } else {
    status = { label: 'Unchanged', tone: 'is-unchanged' }
  }

  return (
    <section className="query-rewrite" aria-label="Query rewrite" aria-busy={!retrieval}>
      <header className="query-rewrite-header">
        <h2>
          <RewriteIcon /> Query rewrite
        </h2>
        <span className={`query-rewrite-status ${status.tone}`}>{status.label}</span>
      </header>

      <dl className="query-rewrite-rows">
        <div className="query-rewrite-row">
          <dt>You asked</dt>
          <dd className={changed ? 'is-original' : undefined}>{query}</dd>
        </div>
        <div className="query-rewrite-row">
          <dt>Searched for</dt>
          <dd className="is-rewritten" aria-live="polite">
            {!retrieval ? (
              <span className="skeleton-line query-rewrite-skeleton" aria-label="Rewriting the query" />
            ) : changed ? (
              rewritten
            ) : (
              <span className="query-rewrite-same">Same as your query</span>
            )}
          </dd>
        </div>
      </dl>
    </section>
  )
}
