const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? ''

export type RetrievalMode = 'bm25' | 'vector' | 'hybrid'

export type SearchRequest = {
  query: string
  mode: RetrievalMode
  rerank: boolean
  rewrite: boolean
  k?: number
  source?: string
}

export type Hit = {
  id: string
  rank: number
  retrieval_rank: number
  source: string
  section: string
  version: string
  path: string
  text: string
  retrieval_score: number
  bm25_rank: number | null
  vector_rank: number | null
  rerank_score: number | null
}

export type SearchResponse = {
  query: string
  retrieval_query: string
  mode: RetrievalMode
  rerank: boolean
  rewrite: boolean
  hits: Hit[]
  timings_ms: Partial<Record<'rewrite' | 'embed' | 'retrieve' | 'rerank' | 'total', number>>
  cost_usd: number
  warnings: string[]
}

export type Citation = {
  id: string
  rank: number
  source: string
  section: string
}

export type DoneEvent = {
  usage: { input_tokens: number | null; output_tokens: number | null }
  timings_ms: { first_token: number | null; total: number }
  cost_usd: number
}

export type SourceSummary = {
  source: string
  version: string
  chunks: number
}

export type ChatHandlers = {
  onRetrieval: (result: SearchResponse) => void
  onToken: (text: string) => void
  onCitations: (citations: Citation[]) => void
  onDone: (done: DoneEvent) => void
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json()
    if (isObject(body) && typeof body.detail === 'string') {
      return body.detail
    }
  } catch {
    // Fall through to the status-based message.
  }
  return `Request failed with status ${response.status}.`
}

export async function fetchSources(signal?: AbortSignal): Promise<SourceSummary[]> {
  const response = await fetch(`${API_BASE_URL}/api/sources`, { signal })
  if (!response.ok) {
    throw new Error(await errorMessage(response))
  }
  return (await response.json()) as SourceSummary[]
}

export async function searchDocuments(
  request: SearchRequest,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  const response = await fetch(`${API_BASE_URL}/api/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
    signal,
  })
  if (!response.ok) {
    throw new Error(await errorMessage(response))
  }
  return (await response.json()) as SearchResponse
}

type ServerSentEvent = { event: string; data: unknown }

function parseSseEvent(rawEvent: string): ServerSentEvent | undefined {
  let event = 'message'
  const data: string[] = []
  for (const line of rawEvent.split(/\r?\n/)) {
    if (line.startsWith(':')) {
      continue
    }
    const separator = line.indexOf(':')
    const field = separator < 0 ? line : line.slice(0, separator)
    const value = separator < 0 ? '' : line.slice(separator + 1).replace(/^ /, '')
    if (field === 'event') {
      event = value
    } else if (field === 'data') {
      data.push(value)
    }
  }
  if (data.length === 0) {
    return undefined
  }
  return { event, data: JSON.parse(data.join('\n')) as unknown }
}

function dispatch(event: ServerSentEvent, handlers: ChatHandlers): void {
  const { data } = event
  if (!isObject(data)) {
    throw new Error(`The server sent an invalid ${event.event} event.`)
  }
  switch (event.event) {
    case 'retrieval':
      if (!Array.isArray(data.hits)) {
        throw new Error('The server sent an invalid retrieval event.')
      }
      handlers.onRetrieval(data as SearchResponse)
      break
    case 'token':
      if (typeof data.text !== 'string') {
        throw new Error('The server sent an invalid token event.')
      }
      handlers.onToken(data.text)
      break
    case 'citations':
      if (!Array.isArray(data.citations)) {
        throw new Error('The server sent an invalid citations event.')
      }
      handlers.onCitations(data.citations as Citation[])
      break
    case 'done':
      handlers.onDone(data as DoneEvent)
      break
    case 'error':
      throw new Error(
        typeof data.message === 'string' ? data.message : 'The server reported an error.',
      )
  }
}

/** POST a question and dispatch the server-sent events as they arrive. */
export async function streamChat(
  request: SearchRequest,
  handlers: ChatHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
    signal,
  })
  if (!response.ok) {
    throw new Error(await errorMessage(response))
  }
  if (!response.body) {
    throw new Error('The response does not contain a readable stream.')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) {
        break
      }
      buffer += decoder.decode(value, { stream: true })
      const completeEvents = buffer.split(/\r?\n\r?\n/)
      buffer = completeEvents.pop() ?? ''
      for (const rawEvent of completeEvents) {
        const event = parseSseEvent(rawEvent)
        if (event) {
          dispatch(event, handlers)
        }
      }
    }
    buffer += decoder.decode()
    const event = buffer.trim() ? parseSseEvent(buffer) : undefined
    if (event) {
      dispatch(event, handlers)
    }
  } finally {
    reader.releaseLock()
  }
}

const DOCS_BASE_URLS: Record<string, string> = {
  python: 'https://docs.python.org/3/',
  postgresql: 'https://www.postgresql.org/docs/18/',
}

/** Link a chunk back to the page it came from in the official docs. */
export function docsUrl(hit: Pick<Hit, 'source' | 'path'>): string | undefined {
  const base = DOCS_BASE_URLS[hit.source]
  return base ? new URL(hit.path, base).toString() : undefined
}
