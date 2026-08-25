/**
 * Knowledge base. Everything the extension clipped into the vault, and the
 * two buttons that turn it into an index and a graph.
 */

import { useCallback, useEffect, useState } from 'react'
import { api, type DocumentRecord, type Stats } from '../api'
import { External } from '../components/marks'

interface Props {
  stats: Stats | null
  onChanged: () => void
}

export function Vault({ stats, onChanged }: Props) {
  const [documents, setDocuments] = useState<DocumentRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [run, setRun] = useState<'scan' | 'graph' | null>(null)
  const [report, setReport] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [filter, setFilter] = useState('')

  const load = useCallback(async () => {
    setLoading(true)
    try {
      setDocuments((await api.documents()).documents)
    } catch (exception) {
      setError((exception as Error).message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { void load() }, [load])

  const start = async (kind: 'scan' | 'graph') => {
    setRun(kind)
    setReport(null)
    setError(null)
    try {
      const result = await api.ingest({ build_graph: kind === 'graph' })
      const ingest = result.ingest as Record<string, number>
      const graph = result.graph as
        { totals?: Record<string, number>; skipped?: string; errors?: string[] } | undefined

      const lines = [
        `${ingest.new ?? 0} new · ${ingest.updated ?? 0} updated · ` +
        `${ingest.unchanged ?? 0} unchanged · ${ingest.skipped ?? 0} skipped`,
      ]
      if (graph?.skipped) lines.push(`Graph: ${graph.skipped}`)
      else if (graph?.totals) {
        lines.push(
          `Graph: ${graph.totals.documents} documents → ${graph.totals.entities} entities, ` +
          `${graph.totals.relationships} relationships`,
        )
      }
      setReport(lines.join('\n'))
      // A run that lost sections to a refused API call still returns 200.
      // Printing only the totals would show it as a thin success.
      setError(graph?.errors?.length ? graph.errors.join('\n') : null)
      await load()
      onChanged()
    } catch (exception) {
      setError((exception as Error).message)
    } finally {
      setRun(null)
    }
  }

  const needle = filter.toLowerCase()
  const visible = documents.filter(
    (d) => !needle || d.title.toLowerCase().includes(needle) || d.path.toLowerCase().includes(needle),
  )
  const busy = run !== null

  return (
    <div className="page">
      <div className="page__inner">
        <div className="toolbar">
          <button className="btn btn--primary" onClick={() => void start('scan')} disabled={busy}>
            {run === 'scan' ? 'Scanning…' : 'Scan vault'}
          </button>
          <button
            className="btn"
            onClick={() => void start('graph')}
            disabled={busy || !stats?.llm.configured}
            title={stats?.llm.configured ? undefined : 'Requires an LLM API key'}
          >
            {run === 'graph' ? 'Building…' : 'Scan and build graph'}
          </button>
          {busy && <span className="spinner" />}
          <input
            className="input"
            value={filter}
            placeholder="Filter…"
            aria-label="Filter documents"
            onChange={(event) => setFilter(event.target.value)}
          />
        </div>

        {busy && (
          <p style={{ color: 'var(--ink-3)', fontSize: 13 }}>
            {run === 'graph'
              ? 'Extracting entities. This calls the model once per section and takes minutes.'
              : 'Reading the vault, chunking what changed, and embedding it.'}
          </p>
        )}

        {report && <pre className="report">{report}</pre>}
        {error && <p className="error" style={{ whiteSpace: 'pre-wrap' }}>{error}</p>}

        <div className="tally">
          <span><b>{documents.length}</b> documents</span>
          <span><b>{stats?.chunks ?? 0}</b> chunks</span>
          <span><b>{stats?.graph.nodes ?? 0}</b> entities</span>
          <span><b>{stats?.graph.relationships ?? 0}</b> relationships</span>
        </div>

        {loading ? (
          <span className="spinner" />
        ) : visible.length === 0 ? (
          <div className="empty">
            <h3 className="empty__title">{filter ? 'Nothing matches that' : 'Nothing indexed yet'}</h3>
            <p className="empty__body">
              {filter ? 'No title or path contains that text.' : 'Clip an article with the extension, then run a scan.'}
            </p>
          </div>
        ) : (
          visible.map((document) => (
            <div className="doc" key={document.document_id}>
              <div style={{ minWidth: 0 }}>
                <div className="doc__title">{document.title}</div>
                <div className="doc__meta">{document.path}</div>
              </div>
              <div className="doc__right">
                <span>{document.word_count.toLocaleString()} words</span>
                <span className={`badge${document.graph_extracted ? ' badge--graph' : ''}`}>
                  {document.graph_extracted ? 'In graph' : 'Indexed'}
                </span>
                {document.url && (
                  <a href={document.url} target="_blank" rel="noreferrer" aria-label={`Open ${document.title}`}>
                    <External size={13} />
                  </a>
                )}
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  )
}
