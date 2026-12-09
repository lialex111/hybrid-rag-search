import { useState } from 'react'
import { docsUrl, type Hit } from '../api'
import { SOURCE_LABELS } from '../labels'
import { ExternalIcon } from './icons'

type SourceCardProps = {
  hit: Hit
  cited: boolean
  active: boolean
  reranked: boolean
  onHover: (id: string | null) => void
}

function shortSection(section: string): string {
  const parts = section.split(' > ')
  return parts.slice(-2).join(' › ')
}

function snippet(hit: Hit): string {
  // Chunk text starts with its heading path; the card already shows it.
  return hit.text.startsWith(hit.section) ? hit.text.slice(hit.section.length).trim() : hit.text
}

export function SourceCard({ hit, cited, active, reranked, onHover }: SourceCardProps) {
  const [expanded, setExpanded] = useState(false)
  const url = docsUrl(hit)
  const moved = hit.retrieval_rank - hit.rank
  const body = snippet(hit)

  return (
    <article
      id={`hit-${hit.id}`}
      className={`source-card${cited ? ' is-cited' : ''}${active ? ' is-active' : ''}`}
      onMouseEnter={() => onHover(hit.id)}
      onMouseLeave={() => onHover(null)}
    >
      <header className="source-card-header">
        <span className="rank" aria-label={`Rank ${hit.rank}`}>
          {hit.rank}
        </span>
        <span className={`badge badge-${hit.source}`}>
          {SOURCE_LABELS[hit.source] ?? hit.source} {hit.version}
        </span>
        {cited && <span className="badge badge-cited">Cited</span>}
        {url && (
          <a className="docs-link" href={url} target="_blank" rel="noreferrer">
            Docs <ExternalIcon />
          </a>
        )}
      </header>

      <h3 className="source-section" title={hit.section}>
        {shortSection(hit.section)}
      </h3>

      <p className={`source-snippet${expanded ? ' is-expanded' : ''}`}>{body}</p>
      {body.length > 260 && (
        <button type="button" className="link-button" onClick={() => setExpanded(!expanded)}>
          {expanded ? 'Show less' : 'Show more'}
        </button>
      )}

      <footer className="signals" aria-label="Retrieval signals">
        <span className={`signal${hit.bm25_rank ? '' : ' is-missing'}`} title="Rank in BM25 keyword search">
          BM25 {hit.bm25_rank ? `#${hit.bm25_rank}` : '—'}
        </span>
        <span className={`signal${hit.vector_rank ? '' : ' is-missing'}`} title="Rank in vector similarity search">
          Vector {hit.vector_rank ? `#${hit.vector_rank}` : '—'}
        </span>
        {hit.rerank_score !== null && (
          <span className="signal signal-rerank" title="Cohere relevance score (0–1)">
            Rerank
            <span className="meter" aria-hidden="true">
              <span style={{ width: `${Math.round(hit.rerank_score * 100)}%` }} />
            </span>
            {hit.rerank_score.toFixed(2)}
          </span>
        )}
        {reranked && moved !== 0 && (
          <span
            className={`signal ${moved > 0 ? 'signal-up' : 'signal-down'}`}
            title={`Position before reranking: #${hit.retrieval_rank}`}
          >
            {moved > 0 ? '▲' : '▼'} {Math.abs(moved)} from #{hit.retrieval_rank}
          </span>
        )}
      </footer>
    </article>
  )
}

export function SourceCardSkeleton() {
  return (
    <div className="source-card skeleton" aria-hidden="true">
      <div className="skeleton-line short" />
      <div className="skeleton-line" />
      <div className="skeleton-line" />
      <div className="skeleton-line medium" />
    </div>
  )
}
