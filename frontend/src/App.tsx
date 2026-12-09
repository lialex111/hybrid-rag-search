import { useEffect, useRef, useState, type FormEvent } from 'react'
import {
  fetchSources,
  searchDocuments,
  streamChat,
  type Citation,
  type DoneEvent,
  type SearchRequest,
  type SearchResponse,
  type SourceSummary,
} from './api'
import { AnswerPanel } from './components/AnswerPanel'
import { Controls, type SearchSettings } from './components/Controls'
import { SOURCE_LABELS } from './labels'
import { PipelineStrip } from './components/PipelineStrip'
import { SourceCard, SourceCardSkeleton } from './components/SourceCard'
import { AlertIcon, ArrowIcon, SearchIcon, StopIcon } from './components/icons'
import './App.css'

type Status = 'idle' | 'busy' | 'done' | 'error'

const EXAMPLES = [
  'In PostgreSQL, what is the default value of work_mem?',
  'How does asyncio.TaskGroup handle a task that raises?',
  'Which PostgreSQL index types support range queries?',
  'What is the difference between __str__ and __repr__?',
]

const DEFAULT_SETTINGS: SearchSettings = {
  mode: 'hybrid',
  rerank: true,
  rewrite: true,
  answer: true,
  source: '',
}

function App() {
  const [query, setQuery] = useState('')
  const [settings, setSettings] = useState<SearchSettings>(DEFAULT_SETTINGS)
  const [submitted, setSubmitted] = useState<SearchSettings | null>(null)
  const [status, setStatus] = useState<Status>('idle')
  const [retrieval, setRetrieval] = useState<SearchResponse | null>(null)
  const [answer, setAnswer] = useState('')
  const [citations, setCitations] = useState<Citation[]>([])
  const [done, setDone] = useState<DoneEvent | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [activeId, setActiveId] = useState<string | null>(null)
  const [sources, setSources] = useState<SourceSummary[]>([])
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    fetchSources(controller.signal)
      .then((summaries) => {
        setSources(summaries)
        setApiOnline(true)
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setApiOnline(false)
        }
      })
    return () => controller.abort()
  }, [])

  const busy = status === 'busy'

  async function run(text: string) {
    const trimmed = text.trim()
    if (!trimmed) {
      return
    }
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller

    const runSettings = { ...settings }
    setSubmitted(runSettings)
    setStatus('busy')
    setRetrieval(null)
    setAnswer('')
    setCitations([])
    setDone(null)
    setError(null)
    setActiveId(null)

    const request: SearchRequest = {
      query: trimmed,
      mode: runSettings.mode,
      rerank: runSettings.rerank,
      rewrite: runSettings.rewrite,
      ...(runSettings.source ? { source: runSettings.source } : {}),
    }

    try {
      if (runSettings.answer) {
        await streamChat(
          request,
          {
            onRetrieval: setRetrieval,
            onToken: (token) => setAnswer((current) => current + token),
            onCitations: setCitations,
            onDone: setDone,
          },
          controller.signal,
        )
      } else {
        setRetrieval(await searchDocuments(request, controller.signal))
      }
      if (!controller.signal.aborted) {
        setStatus('done')
      }
    } catch (caught) {
      if (!controller.signal.aborted) {
        setError(caught instanceof Error ? caught.message : 'The search failed.')
        setStatus('error')
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null
      }
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void run(query)
  }

  function handleStop() {
    abortRef.current?.abort()
    abortRef.current = null
    setStatus('done')
  }

  function handleExample(example: string) {
    setQuery(example)
    void run(example)
  }

  const hits = retrieval?.hits ?? []
  const citedIds = new Set(citations.map((citation) => citation.id))
  const hasRun = submitted !== null
  const showAnswer = submitted?.answer ?? false
  const totalChunks = sources.reduce((sum, source) => sum + source.chunks, 0)
  const rewritten =
    retrieval && retrieval.rewrite && retrieval.retrieval_query !== retrieval.query
      ? retrieval.retrieval_query
      : null

  return (
    <div className={`app${hasRun ? ' has-run' : ''}`}>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <SearchIcon />
          </span>
          <span className="brand-name">Hybrid RAG Search</span>
        </div>
        <div
          className={`status-pill${apiOnline === false ? ' is-offline' : ''}`}
          title={sources
            .map((source) => `${SOURCE_LABELS[source.source] ?? source.source} ${source.version}: ${source.chunks.toLocaleString()} chunks`)
            .join('\n')}
        >
          <span className="status-dot" aria-hidden="true" />
          {apiOnline === null
            ? 'Connecting…'
            : apiOnline
              ? `${totalChunks.toLocaleString()} chunks indexed`
              : 'API offline'}
        </div>
      </header>

      <main className="main">
        <section className="hero">
          {!hasRun && (
            <div className="hero-copy">
              <h1>
                Ask the <span className="gradient-text">Python</span> and{' '}
                <span className="gradient-text">PostgreSQL</span> docs
              </h1>
              <p>
                BM25 keyword search and vector search, fused with reciprocal rank fusion,
                reranked by Cohere, and answered with citations you can check.
              </p>
            </div>
          )}

          <form className="search-form" onSubmit={handleSubmit}>
            <div className="search-box">
              <SearchIcon className="search-icon" />
              <input
                type="text"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Ask a question about Python or PostgreSQL…"
                aria-label="Question"
                maxLength={2000}
                autoFocus
              />
              {busy ? (
                <button type="button" className="search-button is-stop" onClick={handleStop}>
                  <StopIcon /> Stop
                </button>
              ) : (
                <button type="submit" className="search-button" disabled={!query.trim()}>
                  {settings.answer ? 'Ask' : 'Search'} <ArrowIcon />
                </button>
              )}
            </div>
            <Controls settings={settings} sources={sources} disabled={busy} onChange={setSettings} />
          </form>

          {!hasRun && (
            <div className="examples">
              <span className="examples-label">Try</span>
              {EXAMPLES.map((example) => (
                <button key={example} type="button" className="example" onClick={() => handleExample(example)}>
                  {example}
                </button>
              ))}
            </div>
          )}
        </section>

        {hasRun && submitted && (
          <section className="results">
            <PipelineStrip settings={submitted} retrieval={retrieval} done={done} busy={busy} />

            {rewritten && (
              <p className="rewritten">
                <span>Searched for</span> “{rewritten}”
              </p>
            )}

            {error && (
              <div className="banner banner-error" role="alert">
                <AlertIcon /> {error}
              </div>
            )}
            {retrieval?.warnings.map((warning) => (
              <div key={warning} className="banner banner-warning" role="status">
                <AlertIcon /> {warning}
              </div>
            ))}

            <div className={`results-grid${showAnswer ? '' : ' is-search-only'}`}>
              {showAnswer && (retrieval || busy) && (
                <AnswerPanel
                  answer={answer}
                  hits={hits}
                  done={done}
                  streaming={busy}
                  activeId={activeId}
                  onHover={setActiveId}
                />
              )}

              <section className="sources" aria-label="Retrieved sources">
                <header className="panel-header">
                  <h2>Sources</h2>
                  {retrieval && (
                    <span className="muted">
                      Top {hits.length} · {retrieval.timings_ms.total !== undefined && `${Math.round(retrieval.timings_ms.total)} ms`}
                    </span>
                  )}
                </header>
                <div className="source-list">
                  {!retrieval && busy && [0, 1, 2].map((index) => <SourceCardSkeleton key={index} />)}
                  {retrieval && hits.length === 0 && (
                    <p className="empty">No passages matched. Try another phrasing or remove the source filter.</p>
                  )}
                  {hits.map((hit) => (
                    <SourceCard
                      key={hit.id}
                      hit={hit}
                      cited={citedIds.has(hit.id)}
                      active={activeId === hit.id}
                      reranked={retrieval?.rerank ?? false}
                      onHover={setActiveId}
                    />
                  ))}
                </div>
              </section>
            </div>
          </section>
        )}
      </main>

      <footer className="footer">
        Retrieval: BM25 + text-embedding-3-small (pgvector HNSW) · RRF k=60 · Cohere Rerank 3.5
      </footer>
    </div>
  )
}

export default App
