/**
 * Chat. A message list and an input box; sources hang off each answer in a
 * collapsed <details> so they are there when you want them and gone when you
 * do not. Clicking a [n] in the prose opens that list and highlights the row.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import {
  streamChat,
  type ChatEvent,
  type GraphPath,
  type RetrievalSummary,
  type Source,
  type StoredMessage,
} from '../api'
import { Prose } from '../components/Prose'
import { Arrow, External } from '../components/marks'

interface Exchange {
  id: string
  question: string
  answer: string
  sources: Source[]
  graphPaths: GraphPath[]
  summary: RetrievalSummary | null
  streaming: boolean
  error?: string
}

interface Props {
  conversationId: string
  stored: StoredMessage[] | null
  onExchangeCommitted: () => void
  vaultEmpty: boolean
  llmConfigured: boolean
}

export function Chat({ conversationId, stored, onExchangeCommitted, vaultEmpty, llmConfigured }: Props) {
  const [exchanges, setExchanges] = useState<Exchange[]>([])
  const [draft, setDraft] = useState('')
  const [activeMarker, setActiveMarker] = useState<number | null>(null)

  const listRef = useRef<HTMLDivElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  // Rehydrate a conversation picked from the sidebar.
  useEffect(() => {
    setActiveMarker(null)
    if (!stored) { setExchanges([]); return }
    const rebuilt: Exchange[] = []
    for (const message of stored) {
      if (message.role === 'user') {
        rebuilt.push({
          id: `m${message.id}`, question: message.content, answer: '',
          sources: [], graphPaths: [], summary: null, streaming: false,
        })
      } else if (rebuilt.length) {
        const last = rebuilt[rebuilt.length - 1]
        last.answer = message.content
        last.sources = message.payload?.sources ?? []
        last.graphPaths = message.payload?.graph_paths ?? []
        last.summary = message.payload?.retrieval_summary ?? null
      }
    }
    setExchanges(rebuilt)
  }, [stored, conversationId])

  useEffect(() => () => abortRef.current?.abort(), [])

  const current = exchanges[exchanges.length - 1]
  const busy = Boolean(current?.streaming)

  // Follow the stream, but only while the reader is already near the bottom.
  useEffect(() => {
    const list = listRef.current
    if (!list || !busy) return
    if (list.scrollHeight - list.scrollTop - list.clientHeight < 220) {
      list.scrollTop = list.scrollHeight
    }
  }, [current?.answer, busy])

  const send = useCallback(async () => {
    const question = draft.trim()
    if (!question || busy) return

    const id = `x${Date.now()}`
    setDraft('')
    setActiveMarker(null)
    setExchanges((list) => [
      ...list,
      { id, question, answer: '', sources: [], graphPaths: [], summary: null, streaming: true },
    ])

    const patch = (change: Partial<Exchange>) =>
      setExchanges((list) => list.map((x) => (x.id === id ? { ...x, ...change } : x)))

    const controller = new AbortController()
    abortRef.current = controller

    try {
      await streamChat({ message: question, conversation_id: conversationId }, (event: ChatEvent) => {
        if (event.type === 'retrieval') {
          patch({
            sources: event.sources,
            graphPaths: event.graph_paths,
            summary: event.retrieval_summary,
          })
        }
        else if (event.type === 'token') {
          setExchanges((list) => list.map((x) => (x.id === id ? { ...x, answer: x.answer + event.text } : x)))
        } else if (event.type === 'done') patch({ streaming: false, sources: event.sources })
        else if (event.type === 'error') patch({ streaming: false, error: event.message })
      }, controller.signal)
    } catch (error) {
      if ((error as Error).name !== 'AbortError') patch({ streaming: false, error: (error as Error).message })
    } finally {
      patch({ streaming: false })
      abortRef.current = null
      onExchangeCommitted()
    }
  }, [draft, busy, conversationId, onExchangeCommitted])

  const openCitation = (exchangeId: string, marker: number) => {
    setActiveMarker(marker)
    const details = document.getElementById(`sources-${exchangeId}`) as HTMLDetailsElement | null
    if (details) details.open = true
    document.getElementById(`src-${exchangeId}-${marker}`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }

  return (
    <div className="chat">
      <div className="msgs" ref={listRef}>
        <div className="msgs__inner">
          {exchanges.length === 0 ? (
            <div className="empty">
              <h2 className="empty__title">{vaultEmpty ? 'Nothing indexed yet' : 'Ask your knowledge base'}</h2>
              <p className="empty__body">
                {vaultEmpty
                  ? 'Clip an article with the extension, then run a scan from the Knowledge base page.'
                  : 'Every answer comes back with the passages that produced it.'}
              </p>
              {!llmConfigured && <p className="empty__body" style={{ marginTop: 12 }}>Set GROQ_API_KEY in .env to enable answers.</p>}
            </div>
          ) : (
            exchanges.map((exchange) => (
              <div key={exchange.id}>
                <div className="msg msg--user">{exchange.question}</div>

                <div className="msg msg--bot">
                  {exchange.streaming && !exchange.answer ? (
                    <div className="thinking"><span className="spinner" /> Searching your knowledge base…</div>
                  ) : (
                    <Prose
                      markdown={exchange.answer}
                      validMarkers={new Set(exchange.sources.map((s) => s.marker))}
                      activeMarker={activeMarker}
                      onCitationClick={(marker) => openCitation(exchange.id, marker)}
                      streaming={exchange.streaming}
                    />
                  )}

                  {exchange.error && <p className="error">{exchange.error}</p>}

                  {exchange.summary && !exchange.streaming && (
                    <Provenance summary={exchange.summary} graphPaths={exchange.graphPaths} />
                  )}

                  {exchange.sources.length > 0 && (
                    <details className="sources" id={`sources-${exchange.id}`}>
                      <summary>{exchange.sources.length} sources</summary>
                      {exchange.sources.map((source) => (
                        <div
                          key={source.marker}
                          id={`src-${exchange.id}-${source.marker}`}
                          className={`source${activeMarker === source.marker ? ' source--active' : ''}`}
                        >
                          <span className="source__n">[{source.marker}]</span>
                          <div style={{ minWidth: 0 }}>
                            <div className="source__title">{source.title}</div>
                            <div className="source__excerpt">{source.excerpt.slice(0, 220)}…</div>
                          </div>
                          {source.url && (
                            <a href={source.url} target="_blank" rel="noreferrer"
                               aria-label={`Open ${source.title}`} style={{ color: 'var(--ink-3)', marginLeft: 'auto' }}>
                              <External size={13} />
                            </a>
                          )}
                        </div>
                      ))}
                    </details>
                  )}
                </div>
              </div>
            ))
          )}
        </div>
      </div>

      <div className="composer">
        <div className="composer__inner">
          <div className="composer__box">
            <textarea
              className="composer__input"
              rows={1}
              value={draft}
              placeholder="Ask anything…"
              aria-label="Ask a question"
              onChange={(event) => {
                setDraft(event.target.value)
                const el = event.target
                el.style.height = 'auto'
                el.style.height = `${Math.min(el.scrollHeight, 180)}px`
              }}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  void send()
                }
              }}
            />
            {busy ? (
              <button className="btn" onClick={() => abortRef.current?.abort()}>Stop</button>
            ) : (
              <button className="btn btn--primary composer__send" onClick={() => void send()}
                      disabled={!draft.trim()} aria-label="Send">
                <Arrow size={14} />
              </button>
            )}
          </div>
          <p className="composer__hint">
            {llmConfigured ? 'Enter to send · Shift + Enter for a new line' : 'No API key — answers unavailable'}
          </p>
        </div>
      </div>
    </div>
  )
}


/** Where the evidence came from.
 *
 * The whole claim of this system is hybrid retrieval, and that claim is
 * unfalsifiable from the outside: dense-only answers and graph-assisted ones
 * look identical once they are prose. This strip prints the per-method
 * candidate counts the pipeline already records, so "the graph contributed"
 * is something you can read off the answer rather than take on faith.
 */
function Provenance({ summary, graphPaths }: { summary: RetrievalSummary; graphPaths: GraphPath[] }) {
  const counts = summary.candidates_retrieved ?? {}
  const methods: { key: string; label: string }[] = [
    { key: 'dense', label: 'Vector' },
    { key: 'bm25', label: 'Keyword' },
    { key: 'graph', label: 'Graph' },
  ]

  const graphCount = counts.graph ?? 0
  const graphUsed = graphCount > 0 || graphPaths.length > 0 || summary.graph_expanded > 0

  return (
    <details className="prov">
      <summary>
        <span className={graphUsed ? 'prov__dot prov__dot--on' : 'prov__dot'} aria-hidden />
        Retrieval: {summary.query_type}
        {graphUsed
          ? ` · graph contributed ${graphCount} candidate${graphCount === 1 ? '' : 's'}`
          : ' · vector and keyword only'}
      </summary>

      <div className="prov__body">
        <div className="prov__row">
          {methods.map((method) => (
            <span className="prov__stat" key={method.key}>
              <span className="prov__label">{method.label}</span>
              <span className="prov__n">{counts[method.key] ?? 0}</span>
            </span>
          ))}
          <span className="prov__stat">
            <span className="prov__label">Graph hops</span>
            <span className="prov__n">{summary.graph_expanded}</span>
          </span>
          <span className="prov__stat">
            <span className="prov__label">Reranked</span>
            <span className="prov__n">{summary.reranker_used ? summary.reranked_candidates : 'off'}</span>
          </span>
        </div>

        {summary.linked_entities.length > 0 && (
          <div className="prov__line">
            <span className="prov__label">Entities linked from your question:</span>{' '}
            {summary.linked_entities.join(', ')}
          </div>
        )}

        {graphPaths.length > 0 && (
          <div className="prov__line">
            <span className="prov__label">Graph paths used:</span>
            {graphPaths.map((path, index) => (
              <div className="prov__path" key={index}>{path.path}</div>
            ))}
          </div>
        )}

        {!graphUsed && (
          <div className="prov__line prov__warn">
            No graph candidates for this question — the answer rests on vector and
            keyword retrieval alone. Entity-style questions ("who built X",
            "what does X use") are the ones that route through the graph.
          </div>
        )}
      </div>
    </details>
  )
}
