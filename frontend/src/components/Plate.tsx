/**
 * The graph plate.
 *
 * SVG rather than canvas, because this world is drawn with a ruling engine:
 * every edge is a real hairline, every label is real text, and both must stay
 * exactly one device pixel and fully selectable at any zoom. Vector-effect
 * non-scaling-stroke keeps the hairlines honest while the plate zooms.
 *
 * d3-force does the simulation and d3-zoom the transform; React owns the
 * markup. Mixing the two the other way — letting d3 mutate the DOM React
 * thinks it owns — is the classic way this integration breaks.
 */

import { useEffect, useMemo, useRef, useState } from 'react'
import {
  forceCenter, forceCollide, forceLink, forceManyBody, forceSimulation,
  forceX, forceY,
  type Simulation, type SimulationLinkDatum, type SimulationNodeDatum,
} from 'd3-force'
import { select } from 'd3-selection'
// Imported for its side effect: d3-transition augments Selection with
// .transition(), which the fit and zoom-nudge animations call.
import 'd3-transition'
import { zoom, zoomIdentity, type ZoomBehavior, type ZoomTransform } from 'd3-zoom'
import type { GraphEdge, GraphNode } from '../api'
import { Fit, ZoomIn, ZoomOut } from './marks'

type Node = GraphNode & SimulationNodeDatum
type Link = SimulationLinkDatum<Node> & { relation: string; confidence: number; evidence_count: number }

interface Props {
  nodes: GraphNode[]
  edges: GraphEdge[]
  selectedNode: string | null
  selectedEdge: { source: string; relation: string; target: string } | null
  focusNode: string | null
  onSelectNode: (id: string | null) => void
  onSelectEdge: (edge: { source: string; relation: string; target: string } | null) => void
}

/** Entity types get a drawn form, not just a colour: shape survives greyscale. */
function nodeShape(type: string): 'square' | 'circle' | 'diamond' | 'triangle' {
  if (type === 'Person') return 'circle'
  if (type === 'Organization') return 'square'
  if (['AI_Model', 'AI_Product', 'Software', 'Framework', 'Library', 'Database', 'API', 'Protocol'].includes(type))
    return 'diamond'
  return 'triangle'
}

/** Colour carries the family, shape carries the type. Two channels, because a
 *  plate of fifty identical outlines is a hairball no matter how it is laid
 *  out — and the legend below is generated from this same table. */
const FAMILY: { label: string; colour: string; types: string[] }[] = [
  { label: 'People', colour: '#d97706', types: ['Person'] },
  { label: 'Organizations', colour: '#2563eb', types: ['Organization'] },
  { label: 'Models & products', colour: '#7c3aed', types: ['AI_Model', 'AI_Product'] },
  { label: 'Software', colour: '#0891b2', types: ['Software', 'Framework', 'Library', 'API', 'Protocol'] },
  { label: 'Data stores', colour: '#059669', types: ['Database', 'Dataset', 'Benchmark'] },
  { label: 'Algorithms & methods', colour: '#db2777', types: ['Algorithm', 'Method'] },
  { label: 'Infrastructure', colour: '#ea580c', types: ['Hardware', 'Cloud_Service'] },
  { label: 'Research', colour: '#4f46e5', types: ['Research_Paper'] },
  { label: 'Places & markets', colour: '#65a30d', types: ['Location', 'Industry'] },
  // Taxonomy from frontmatter, not extracted facts. Grey on purpose: it is
  // scaffolding, and colouring it like evidence would misrepresent it.
  { label: 'Source documents', colour: '#111827', types: ['Document'] },
  { label: 'Categories', colour: '#64748b', types: ['Topic'] },
  { label: 'Tags', colour: '#94a3b8', types: ['Tag'] },
]

const COLOUR_BY_TYPE = new Map<string, string>(
  FAMILY.flatMap((f) => f.types.map((t) => [t, f.colour] as [string, string])),
)

function colourFor(type: string): string {
  return COLOUR_BY_TYPE.get(type) ?? '#8b8d95'
}

export function Plate({
  nodes, edges, selectedNode, selectedEdge, focusNode,
  onSelectNode, onSelectEdge,
}: Props) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const svgRef = useRef<SVGSVGElement>(null)
  const simRef = useRef<Simulation<Node, Link> | null>(null)
  const zoomRef = useRef<ZoomBehavior<SVGSVGElement, unknown> | null>(null)

  const [transform, setTransform] = useState<ZoomTransform>(zoomIdentity)
  const [tick, setTick] = useState(0)
  const [settled, setSettled] = useState(0)
  const [size, setSize] = useState({ width: 800, height: 600 })

  // Simulation nodes are mutable objects d3 writes x/y onto; rebuilding them
  // on every render would restart the layout, so they are memoised on identity.
  const { simNodes, simLinks } = useMemo(() => {
    const byId = new Map<string, Node>()
    const simNodes = nodes.map((n) => {
      const node: Node = { ...n }
      byId.set(n.id, node)
      return node
    })
    const simLinks = edges
      .filter((e) => byId.has(e.source) && byId.has(e.target))
      .map((e) => ({
        source: byId.get(e.source)!,
        target: byId.get(e.target)!,
        relation: e.relation,
        confidence: e.confidence,
        evidence_count: e.evidence_count,
      }))
    return { simNodes, simLinks }
  }, [nodes, edges])

  useEffect(() => {
    const element = wrapRef.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      setSize({ width: entry.contentRect.width, height: entry.contentRect.height })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    simRef.current?.stop()
    if (!simNodes.length) { setTick((t) => t + 1); return }

    // Repulsion scales down as the plate fills: a charge tuned for a dozen
    // nodes throws a hundred of them off the canvas, and forceCenter only
    // recentres the mean, so the spread keeps growing. The x/y forces pull
    // every node gently home, which bounds the extent the fit has to cover.
    const charge = Math.max(-420, -3400 / Math.max(simNodes.length, 1) - 90)

    const simulation = forceSimulation<Node, Link>(simNodes)
      .force('link', forceLink<Node, Link>(simLinks).id((d) => d.id).distance(78).strength(0.55))
      .force('charge', forceManyBody().strength(charge).distanceMax(420))
      .force('center', forceCenter(size.width / 2, size.height / 2))
      .force('x', forceX(size.width / 2).strength(0.05))
      .force('y', forceY(size.height / 2).strength(0.07))
      .force('collide', forceCollide<Node>().radius((d) => 14 + Math.min((d.name?.length ?? 6) * 1.2, 34)))
      .alphaDecay(0.045)

    simulation.on('tick', () => setTick((t) => t + 1))
    simulation.on('end', () => setSettled((n) => n + 1))
    simRef.current = simulation
    return () => { simulation.stop() }
  }, [simNodes, simLinks, size.width, size.height])

  useEffect(() => {
    const svg = svgRef.current
    if (!svg) return
    const behaviour = zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.15, 4])
      .on('zoom', (event) => setTransform(event.transform))
    select(svg).call(behaviour)
    zoomRef.current = behaviour
    return () => { select(svg).on('.zoom', null) }
  }, [])

  const fit = () => {
    const svg = svgRef.current
    const behaviour = zoomRef.current
    if (!svg || !behaviour || !simNodes.length) return

    const xs = simNodes.map((n) => n.x ?? 0)
    const ys = simNodes.map((n) => n.y ?? 0)
    const pad = 80
    const minX = Math.min(...xs) - pad, maxX = Math.max(...xs) + pad
    const minY = Math.min(...ys) - pad, maxY = Math.max(...ys) + pad
    const scale = Math.min(size.width / (maxX - minX), size.height / (maxY - minY), 1.6)

    select(svg).transition().duration(420).call(
      behaviour.transform,
      zoomIdentity
        .translate(size.width / 2, size.height / 2)
        .scale(Number.isFinite(scale) ? scale : 1)
        .translate(-(minX + maxX) / 2, -(minY + maxY) / 2),
    )
  }

  const nudge = (factor: number) => {
    const svg = svgRef.current
    if (!svg || !zoomRef.current) return
    select(svg).transition().duration(200).call(zoomRef.current.scaleBy, factor)
  }

  useEffect(() => {
    if (!simNodes.length) return
    fit()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settled])

  const neighbours = useMemo(() => {
    const active = focusNode ?? selectedNode
    if (!active) return null
    const set = new Set<string>([active])
    for (const link of simLinks) {
      const s = (link.source as Node).id, t = (link.target as Node).id
      if (s === active) set.add(t)
      if (t === active) set.add(s)
    }
    return set
  }, [focusNode, selectedNode, simLinks])

  const dimmed = (id: string) => Boolean(neighbours && !neighbours.has(id))

  // A sparse plate stays fully labelled at any zoom; a dense one sheds labels
  // as you pull back, because overlapping text is worse than none.
  const showNodeLabels = simNodes.length <= 60 || transform.k > 0.5
  const showEdgeLabels = simLinks.length <= 40 || transform.k > 0.9

  return (
    <div className="canvas-wrap" ref={wrapRef}>
      <svg
        ref={svgRef}
        role="application"
        aria-label={`Knowledge graph: ${nodes.length} entities, ${edges.length} relationships`}
        onClick={(event) => {
          if (event.target === svgRef.current) { onSelectNode(null); onSelectEdge(null) }
        }}
      >
        <defs>
          <marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4"
                  markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0.5 1L7 4L0.5 7" fill="none" stroke="var(--rule-strong)" strokeWidth="1" />
          </marker>
          <marker id="arrow-live" viewBox="0 0 8 8" refX="7" refY="4"
                  markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0.5 1L7 4L0.5 7" fill="none" stroke="var(--rubric)" strokeWidth="1" />
          </marker>
        </defs>

        <g transform={transform.toString()} data-tick={tick}>
          {simLinks.map((link, index) => {
            const source = link.source as Node
            const target = link.target as Node
            const active =
              selectedEdge?.source === source.id &&
              selectedEdge?.target === target.id &&
              selectedEdge?.relation === link.relation
            const faded = dimmed(source.id) && dimmed(target.id)
            // Provenance is not a fact. Drawn faint and dashed so the reader
            // can see which document supplied an entity without mistaking the
            // line for something the article asserted.
            const provenance = (link as unknown as { provenance?: boolean }).provenance
            const crossDoc = (link as unknown as { cross_document?: boolean }).cross_document

            const midX = ((source.x ?? 0) + (target.x ?? 0)) / 2
            const midY = ((source.y ?? 0) + (target.y ?? 0)) / 2

            return (
              <g
                key={`${source.id}-${link.relation}-${target.id}-${index}`}
                opacity={faded ? 0.14 : 1}
                style={{ cursor: 'pointer' }}
                onClick={(event) => {
                  event.stopPropagation()
                  onSelectEdge({ source: source.id, relation: link.relation, target: target.id })
                }}
              >
                {/* A fat invisible line makes a 1px hairline clickable. */}
                <line
                  x1={source.x} y1={source.y} x2={target.x} y2={target.y}
                  stroke="transparent" strokeWidth={11}
                />
                <line
                  x1={source.x} y1={source.y} x2={target.x} y2={target.y}
                  stroke={active ? 'var(--rubric)'
                        : provenance ? 'var(--rule-strong)'
                        : crossDoc ? '#c2410c' : 'var(--ink-3)'}
                  strokeWidth={active ? 2.5 : provenance ? 0.8 : crossDoc ? 2.5 : 1.5}
                  strokeOpacity={provenance ? 0.45 : 1}
                  vectorEffect="non-scaling-stroke"
                  strokeDasharray={provenance ? '2 4' : link.confidence < 0.7 ? '3 3' : undefined}
                  markerEnd={active ? 'url(#arrow-live)' : 'url(#arrow)'}
                />
                {showEdgeLabels && !provenance && (
                  <text
                    x={midX} y={midY - 4}
                    textAnchor="middle"
                    fontFamily="var(--font-mono)"
                    fontSize={9}
                    letterSpacing="0.04em"
                    fill={active ? 'var(--rubric)' : 'var(--ink-3)'}
                    style={{ pointerEvents: 'none', userSelect: 'none' }}
                  >
                    {link.relation}
                  </text>
                )}
              </g>
            )
          })}

          {simNodes.map((node) => {
            const active = node.id === selectedNode
            const faded = dimmed(node.id)
            const shape = nodeShape(node.entity_type)
            const colour = colourFor(node.entity_type)
            // Degree is the one honest measure of importance the graph has, so
            // it sets the radius. Square-rooted, or one hub swamps the plate.
            const r = (active ? 7 : 5) + Math.min(5, Math.sqrt(node.degree ?? 0) * 1.6)
            const fill = active ? colour : `${colour}26`
            const stroke = colour
            const isDocument = node.entity_type === 'Document'
            const shared = (node as unknown as { shared?: boolean }).shared

            return (
              <g
                key={node.id}
                transform={`translate(${node.x ?? 0},${node.y ?? 0})`}
                opacity={faded ? 0.2 : 1}
                style={{ cursor: 'pointer' }}
                onClick={(event) => { event.stopPropagation(); onSelectNode(node.id) }}
              >
                <circle r={13} fill="transparent" />
                {/* A source document is the root of everything under it, so it
                    is drawn as a slab rather than a point. */}
                {isDocument && (
                  <rect x={-13} y={-9} width={26} height={18} rx={3}
                        fill={active ? colour : '#11182733'} stroke={colour}
                        strokeWidth={2} vectorEffect="non-scaling-stroke" />
                )}
                {/* Ring = this entity appears in more than one document. It is
                    where two articles join, which is the whole point of a
                    cross-document graph. */}
                {shared && !isDocument && (
                  <circle r={r + 4} fill="none" stroke="#c2410c" strokeWidth={1.5}
                          strokeDasharray="2 2" vectorEffect="non-scaling-stroke" />
                )}
                {!isDocument && shape === 'circle' && (
                  <circle r={r} fill={fill} stroke={stroke} strokeWidth={active ? 2 : 1.5}
                          vectorEffect="non-scaling-stroke" />
                )}
                {!isDocument && shape === 'square' && (
                  <rect x={-r} y={-r} width={r * 2} height={r * 2} rx={1}
                        fill={fill} stroke={stroke} strokeWidth={active ? 2 : 1.5}
                        vectorEffect="non-scaling-stroke" />
                )}
                {!isDocument && shape === 'diamond' && (
                  <path d={`M0 ${-r - 1}L${r + 1} 0L0 ${r + 1}L${-r - 1} 0Z`}
                        fill={fill} stroke={stroke} strokeWidth={active ? 2 : 1.5}
                        vectorEffect="non-scaling-stroke" />
                )}
                {!isDocument && shape === 'triangle' && (
                  <path d={`M0 ${-r - 1}L${r + 1} ${r}L${-r - 1} ${r}Z`}
                        fill={fill} stroke={stroke} strokeWidth={active ? 2 : 1.5}
                        vectorEffect="non-scaling-stroke" />
                )}
                {(showNodeLabels || active || isDocument) && (
                  <text
                    x={0} y={r + 12}
                    textAnchor="middle"
                    fontFamily="var(--font-text)"
                    fontSize={isDocument ? 12 : 11}
                    fontWeight={isDocument || active ? 700 : 400}
                    fill={active ? 'var(--rubric)' : 'var(--ink)'}
                    style={{ pointerEvents: 'none', userSelect: 'none' }}
                  >
                    {node.name.length > 26 ? `${node.name.slice(0, 25)}…` : node.name}
                  </text>
                )}
              </g>
            )
          })}
        </g>
      </svg>

      <div className="canvas__controls">
        <button className="btn" onClick={() => nudge(1.4)} aria-label="Zoom in"><ZoomIn size={13} /></button>
        <button className="btn" onClick={() => nudge(0.7)} aria-label="Zoom out"><ZoomOut size={13} /></button>
        <button className="btn" onClick={fit} aria-label="Fit to plate"><Fit size={13} /></button>
      </div>

      <Legend nodes={nodes} edges={edges} />
    </div>
  )
}


/** The legend names what is actually on the plate, with counts, so it doubles
 *  as a census. A fixed four-row key that lists families the graph does not
 *  contain is decoration; this is not. */
function Legend({ nodes, edges }: { nodes: GraphNode[]; edges: GraphEdge[] }) {
  const present = useMemo(() => {
    const counts = new Map<string, number>()
    for (const node of nodes) {
      const family = FAMILY.find((f) => f.types.includes(node.entity_type))
      const label = family?.label ?? 'Other'
      counts.set(label, (counts.get(label) ?? 0) + 1)
    }
    return FAMILY.map((f) => ({ ...f, count: counts.get(f.label) ?? 0 }))
      .filter((f) => f.count > 0)
      .concat(
        counts.has('Other')
          ? [{ label: 'Other', colour: '#8b8d95', types: [], count: counts.get('Other')! }]
          : [],
      )
  }, [nodes])

  const weak = edges.filter((e) => !e.provenance && e.confidence < 0.7).length
  const shared = nodes.filter((n) => n.shared).length
  const isolated = nodes.filter((n) => n.entity_type !== 'Document' && !(n.degree ?? 0)).length

  return (
    <div className="canvas__legend">
      <div className="legend__head">
        <strong>{nodes.filter((n) => n.entity_type !== 'Document').length}</strong> entities
        {' · '}<strong>{edges.filter((e) => !e.provenance).length}</strong> relationships
        {nodes.some((n) => n.entity_type === 'Document') &&
          <> · <strong>{nodes.filter((n) => n.entity_type === 'Document').length}</strong> sources</>}
      </div>

      <div className="legend__grid">
        {present.map((family) => (
          <div className="legend__row" key={family.label}>
            <span className="legend__swatch" style={{ background: `${family.colour}33`, borderColor: family.colour }} />
            <span className="legend__label">{family.label}</span>
            <span className="legend__n">{family.count}</span>
          </div>
        ))}
      </div>

      <div className="legend__notes">
        {shared > 0 && (
          <div><span className="legend__ring" /> {shared} entities appear in more than one document</div>
        )}
        <div>Faint dashed = which document mentions an entity</div>
        <div>Node size = number of relationships</div>
        {weak > 0 && <div>Dashed edge = confidence below 0.70 ({weak})</div>}
        {isolated > 0 && (
          <div className="legend__warn">
            {isolated} entities have no relationship yet
          </div>
        )}
      </div>
    </div>
  )
}
