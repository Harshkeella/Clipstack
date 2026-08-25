/**
 * Graph. The plate, a search box, and a panel showing whatever you clicked —
 * for an edge that means the sentences that produced it, which is the only
 * way to tell whether the model got the relationship right.
 */

import { useCallback, useEffect, useState } from 'react'
import { api, type GraphEdge, type GraphNode } from '../api'
import { Plate } from '../components/Plate'
import { Close, External } from '../components/marks'

type EdgeRef = { source: string; relation: string; target: string }

export function Graph({ graphEmpty }: { graphEmpty: boolean }) {
  const [nodes, setNodes] = useState<GraphNode[]>([])
  const [edges, setEdges] = useState<GraphEdge[]>([])
  const [search, setSearch] = useState('')
  const [committed, setCommitted] = useState('')
  const [showHierarchy, setShowHierarchy] = useState(false)
  const [showDocuments, setShowDocuments] = useState(true)

  const [selectedNode, setSelectedNode] = useState<string | null>(null)
  const [selectedEdge, setSelectedEdge] = useState<EdgeRef | null>(null)
  const [nodeDetail, setNodeDetail] = useState<Awaited<ReturnType<typeof api.graphNode>> | null>(null)
  const [edgeDetail, setEdgeDetail] = useState<Awaited<ReturnType<typeof api.graphEdge>> | null>(null)

  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const result = await api.graph({
        search: committed || undefined,
        limit: 250,
        include_hierarchy: showHierarchy,
        include_documents: showDocuments,
        // Source roots only make sense with everything they introduced, so
        // this view does not hide entities that happen to have no edge yet.
        min_degree: showDocuments ? 0 : undefined,
      })
      setNodes(result.nodes)
      setEdges(result.edges)
    } catch (exception) {
      setError((exception as Error).message)
    } finally {
      setLoading(false)
    }
  }, [committed, showHierarchy, showDocuments])

  useEffect(() => { void load() }, [load])

  useEffect(() => {
    if (!selectedNode) { setNodeDetail(null); return }
    setSelectedEdge(null)
    api.graphNode(selectedNode, 1).then(setNodeDetail).catch(() => setNodeDetail(null))
  }, [selectedNode])

  useEffect(() => {
    if (!selectedEdge) { setEdgeDetail(null); return }
    setSelectedNode(null)
    api.graphEdge(selectedEdge.source, selectedEdge.relation, selectedEdge.target)
      .then(setEdgeDetail)
      .catch(() => setEdgeDetail(null))
  }, [selectedEdge])

  if (graphEmpty && !loading && !nodes.length) {
    return (
      <div className="empty">
        <h2 className="empty__title">The graph is empty</h2>
        <p className="empty__body">
          Nothing has been extracted yet. Run <strong>Scan and build graph</strong> from
          the Knowledge base page.
        </p>
      </div>
    )
  }

  const closePanel = () => { setSelectedNode(null); setSelectedEdge(null) }

  return (
    <div className="graph">
      <div style={{ flex: 1, position: 'relative', minWidth: 0, display: 'flex' }}>
        <form
          className="graph__search"
          onSubmit={(event) => { event.preventDefault(); setCommitted(search.trim()) }}
        >
          <input
            className="input"
            value={search}
            placeholder="Search entities…"
            aria-label="Search entities"
            onChange={(event) => setSearch(event.target.value)}
          />
          <label className="graph__toggle">
            <input
              type="checkbox"
              checked={showDocuments}
              onChange={(event) => setShowDocuments(event.target.checked)}
            />
            Show source documents
          </label>
          <label className="graph__toggle">
            <input
              type="checkbox"
              checked={showHierarchy}
              onChange={(event) => setShowHierarchy(event.target.checked)}
            />
            Show category hierarchy
          </label>
        </form>

        {error && <p className="error" style={{ position: 'absolute', top: 60, left: 12 }}>{error}</p>}
        {loading && <span className="spinner" style={{ position: 'absolute', top: 22, left: 268 }} />}

        <Plate
          nodes={nodes}
          edges={edges}
          selectedNode={selectedNode}
          selectedEdge={selectedEdge}
          focusNode={null}
          onSelectNode={setSelectedNode}
          onSelectEdge={setSelectedEdge}
        />
      </div>

      {(nodeDetail || edgeDetail) && (
        <aside className="panel">
          <button className="btn btn--bare" style={{ float: 'right' }} onClick={closePanel} aria-label="Close">
            <Close size={14} />
          </button>

          {nodeDetail && (
            <>
              <h2 className="panel__title">{nodeDetail.node.name}</h2>
              <p className="caps caps--quiet">{nodeDetail.node.entity_type}</p>
              {nodeDetail.node.description && <p>{nodeDetail.node.description}</p>}

              <p className="caps caps--quiet" style={{ marginTop: 16 }}>
                {nodeDetail.neighbourhood.edges.length} relationships
              </p>
              {nodeDetail.neighbourhood.edges.map((edge, index) => (
                <button
                  key={index}
                  className="panel__row"
                  style={{ display: 'block', width: '100%', textAlign: 'left', border: 0, background: 'none', cursor: 'pointer' }}
                  onClick={() => setSelectedEdge({ source: edge.source, relation: edge.relation, target: edge.target })}
                >
                  {edge.source} <span className="caps caps--rubric">{edge.relation}</span> {edge.target}
                </button>
              ))}

              {nodeDetail.node.documents.length > 0 && (
                <>
                  <p className="caps caps--quiet" style={{ marginTop: 16 }}>Mentioned in</p>
                  {nodeDetail.node.documents.map((document) => (
                    <div className="panel__row" key={document.id}>
                      {document.title}
                      {document.url && (
                        <a href={document.url} target="_blank" rel="noreferrer"
                           aria-label={`Open ${document.title}`} style={{ marginLeft: 6 }}>
                          <External size={11} />
                        </a>
                      )}
                    </div>
                  ))}
                </>
              )}
            </>
          )}

          {edgeDetail && (
            <>
              <h2 className="panel__title">
                {edgeDetail.source.name} <span className="caps caps--rubric">{edgeDetail.relation}</span> {edgeDetail.target.name}
              </h2>
              <p className="caps caps--quiet">Confidence {edgeDetail.confidence.toFixed(2)}</p>

              <p className="caps caps--quiet" style={{ marginTop: 16 }}>
                Evidence ({edgeDetail.evidence.length})
              </p>
              {edgeDetail.evidence.map((item, index) => (
                <div className="panel__row" key={index}>
                  <div style={{ color: 'var(--ink-2)' }}>“{item.text}”</div>
                  <div className="caps caps--quiet" style={{ marginTop: 4 }}>{item.document_title}</div>
                </div>
              ))}
            </>
          )}
        </aside>
      )}
    </div>
  )
}
