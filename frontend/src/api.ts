/**
 * Backend client.
 *
 * One `request` helper plus a typed surface. The chat endpoint streams
 * server-sent events, and it is a POST, so EventSource cannot be used — the
 * stream is read off the fetch body reader instead.
 */

export const API = import.meta.env.VITE_API ?? 'http://127.0.0.1:8000'

export type RetrievalMethod = 'dense' | 'bm25' | 'graph'

export interface EvidenceRef {
  document_id: string
  document_title: string
  url: string
  chunk_id: string
  heading: string
  text: string
  confidence: number
  extracted_at: string
}

export interface Source {
  marker: number
  kind: 'text' | 'graph'
  chunk_id: string
  document_id: string
  title: string
  url: string
  heading: string
  heading_path: string[]
  excerpt: string
  retrieval_method: RetrievalMethod[]
  rerank_score: number | null
  rrf_score: number
  source_ranks: Partial<Record<RetrievalMethod, number>>
  path?: string
  nodes?: string[]
  relationships?: string[]
  hops?: number
  evidence?: EvidenceRef[]
}

export interface GraphPath {
  path: string
  nodes: string[]
  relationships: string[]
  hops: number | null
  marker: number
  evidence: EvidenceRef[]
}

export interface RetrievalSummary {
  query_type: string
  methods_used: RetrievalMethod[]
  description: string
  linked_entities: string[]
  candidates_retrieved: Record<string, number>
  fused_candidates: number
  reranked_candidates: number
  final_evidence_count: number
  reranker_used: boolean
  graph_expanded: number
  seconds: number
}

export interface Answer {
  answer: string
  sources: Source[]
  graph_paths: GraphPath[]
  retrieval_summary: RetrievalSummary
}

export interface Stats {
  vault: string
  documents: { documents: number; chunks: number; graph_documents: number }
  chunks: number
  graph: {
    nodes: number
    relationships: number
    by_type?: Record<string, number>
    by_relation?: Record<string, number>
    error?: string
  }
  llm: { provider: string; model: string; configured: boolean }
}

export interface Conversation {
  id: string
  title: string
  created_at: string
  updated_at: string
  message_count: number
}

export interface StoredMessage {
  id: number
  role: 'user' | 'assistant'
  content: string
  payload: { sources?: Source[]; graph_paths?: GraphPath[]; retrieval_summary?: RetrievalSummary }
  created_at: string
}

export interface DocumentRecord {
  document_id: string
  path: string
  title: string
  url: string
  source: string
  author: string
  published_date: string
  category: string
  subcategory: string
  tags: string[]
  word_count: number
  chunk_count: number
  graph_extracted: number
  updated_at: string
}

export interface GraphNode {
  id: string
  name: string
  entity_type: string
  description?: string
  aliases?: string[]
  degree?: number
  /** Source documents this entity was extracted from. */
  document_ids?: string[]
  /** True when more than one document mentions it — a cross-document bridge. */
  shared?: boolean
  /** How entity resolution decided this node's identity. Human-readable. */
  resolution?: string
  normalized_name?: string
}

export interface GraphEdge {
  source: string
  target: string
  relation: string
  confidence: number
  evidence_count: number
  source_documents: string[]
  /** Endpoints share no source file. */
  cross_document?: boolean
  /** A document→entity MENTIONS edge, not an extracted fact. */
  provenance?: boolean
}

export interface Ontology {
  node_types: { name: string; group: string }[]
  relationship_types: { name: string; sources: string[]; targets: string[]; weak: boolean }[]
  by_type: Record<string, { relation: string; targets: string[] }[]>
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`${response.status} ${response.statusText}${detail ? ` — ${detail.slice(0, 200)}` : ''}`)
  }
  return response.json() as Promise<T>
}

export const api = {
  stats: () => request<Stats>('/api/stats'),
  health: () => request<{ ok: boolean; stores: Record<string, { ok: boolean }> }>('/api/health'),
  ontology: () => request<Ontology>('/api/ontology'),

  conversations: () => request<{ conversations: Conversation[] }>('/api/conversations'),
  conversation: (id: string) =>
    request<{ id: string; title: string; messages: StoredMessage[] }>(`/api/conversations/${id}`),
  deleteConversation: (id: string) =>
    request<{ ok: boolean }>(`/api/conversations/${id}`, { method: 'DELETE' }),

  documents: () => request<{ documents: DocumentRecord[]; stats: Stats['documents'] }>('/api/documents'),
  document: (id: string) => request<DocumentRecord & { chunks: unknown[] }>(`/api/documents/${id}`),

  ingest: (body: { force?: boolean; build_graph?: boolean; limit?: number | null }) =>
    request<{ ingest: Record<string, unknown>; graph?: Record<string, unknown> }>('/api/ingest', {
      method: 'POST',
      body: JSON.stringify({ force: false, limit: null, build_graph: false, ...body }),
    }),

  graph: (params: {
    node_types?: string[]
    relation_types?: string[]
    search?: string
    document_id?: string
    limit?: number
    /** 0 keeps entities that have no relationships yet. The endpoint defaults
     *  to 1, which hides every isolated node — on a young graph that is most
     *  of it, and an empty canvas reads as a broken page. */
    min_degree?: number
    /** Topic/Tag taxonomy nodes built from frontmatter, off by default. */
    include_hierarchy?: boolean
    /** Source documents as root nodes, with their MENTIONS edges. */
    include_documents?: boolean
  }) => {
    const query = new URLSearchParams()
    if (params.node_types?.length) query.set('node_types', params.node_types.join(','))
    if (params.relation_types?.length) query.set('relation_types', params.relation_types.join(','))
    if (params.search) query.set('search', params.search)
    if (params.document_id) query.set('document_id', params.document_id)
    query.set('min_degree', String(params.min_degree ?? 0))
    if (params.include_hierarchy) query.set('include_hierarchy', 'true')
    if (params.include_documents) query.set('include_documents', 'true')
    query.set('limit', String(params.limit ?? 250))
    return request<{ nodes: GraphNode[]; edges: GraphEdge[]; truncated: boolean }>(`/api/graph?${query}`)
  },

  graphNode: (id: string, hops = 1) =>
    request<{
      node: GraphNode & { documents: { id: string; title: string; url: string }[]; degree: number }
      neighbourhood: { nodes: GraphNode[]; edges: GraphEdge[] }
    }>(`/api/graph/node/${id}?hops=${hops}`),

  graphEdge: (source: string, relation: string, target: string) =>
    request<{
      source: GraphNode
      target: GraphNode
      relation: string
      confidence: number
      evidence: EvidenceRef[]
      source_documents: string[]
    }>(`/api/graph/edge?source=${encodeURIComponent(source)}&relation=${relation}&target=${encodeURIComponent(target)}`),

  graphSearch: (q: string) =>
    request<{ results: GraphNode[] }>(`/api/graph/search?q=${encodeURIComponent(q)}`),
}

/** Events the chat stream emits, in the order they arrive. */
export type ChatEvent =
  | { type: 'retrieval'; sources: Source[]; graph_paths: GraphPath[]; retrieval_summary: RetrievalSummary }
  | { type: 'token'; text: string }
  | { type: 'done'; sources: Source[]; cited_markers: number[] }
  | { type: 'error'; message: string }

/**
 * Stream one answer.
 *
 * Retrieval finishes before the first token, so the `retrieval` event lands
 * early and the citation panel can render while the prose is still arriving.
 */
export async function streamChat(
  body: { message: string; conversation_id?: string; top_k?: number },
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...body, stream: true }),
    signal,
  })

  if (!response.ok || !response.body) {
    throw new Error(`Chat failed: ${response.status} ${response.statusText}`)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })

    // SSE frames are separated by a blank line. Anything after the last
    // separator is a partial frame and stays in the buffer.
    const frames = buffer.split('\n\n')
    buffer = frames.pop() ?? ''

    for (const frame of frames) {
      const line = frame.split('\n').find((l) => l.startsWith('data:'))
      if (!line) continue
      try {
        onEvent(JSON.parse(line.slice(5).trim()) as ChatEvent)
      } catch {
        // A frame we cannot parse is one event lost, not a dead stream.
      }
    }
  }
}
