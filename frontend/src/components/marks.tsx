/**
 * Drawn marks.
 *
 * Every icon in this interface is a printer's or engraver's mark, drawn on the
 * same 16-unit grid at a single hairline weight, so they sit in the ruling
 * engine's grammar rather than arriving from an icon library with its own
 * opinions about roundness.
 */

interface MarkProps {
  size?: number
  className?: string
}

const base = (size: number) => ({
  width: size,
  height: size,
  viewBox: '0 0 16 16',
  fill: 'none' as const,
  stroke: 'currentColor',
  strokeWidth: 1,
  vectorEffect: 'non-scaling-stroke' as const,
  'aria-hidden': true,
})

/** The reference mark. Siglum' own device: a cross with a cut centre. */
export function Reference({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <path d="M8 1.5v4.2M8 10.3v4.2M1.5 8h4.2M10.3 8h4.2" />
      <rect x="6.4" y="6.4" width="3.2" height="3.2" />
    </svg>
  )
}

/** Dense retrieval: concentric proximity. */
export function DenseMark({ size = 8, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <circle cx="8" cy="8" r="6.5" />
      <circle cx="8" cy="8" r="2.2" fill="currentColor" stroke="none" />
    </svg>
  )
}

/** BM25: a struck tally, the lexical count. */
export function LexicalMark({ size = 8, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <path d="M3 2v12M7 2v12M11 2v12M1.5 11.5L13.5 4" />
    </svg>
  )
}

/** Graph: two nodes and the edge between them. */
export function GraphMark({ size = 8, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <circle cx="3.5" cy="12.5" r="2.2" />
      <circle cx="12.5" cy="3.5" r="2.2" />
      <path d="M5.2 10.8L10.8 5.2" />
    </svg>
  )
}

export function Arrow({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <path d="M2 8h11M9.5 4.5L13 8l-3.5 3.5" />
    </svg>
  )
}

export function Plus({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <path d="M8 2.5v11M2.5 8h11" />
    </svg>
  )
}

export function Close({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" />
    </svg>
  )
}

export function Search({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <circle cx="7" cy="7" r="4.5" />
      <path d="M10.4 10.4L14 14" />
    </svg>
  )
}

export function Menu({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <path d="M2 4h12M2 8h12M2 12h12" />
    </svg>
  )
}

/** Fit-to-plate: the registration frame drawing itself inward. */
export function Fit({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <path d="M2 5.5V2h3.5M10.5 2H14v3.5M14 10.5V14h-3.5M5.5 14H2v-3.5" />
    </svg>
  )
}

export function ZoomIn({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <circle cx="7" cy="7" r="4.5" />
      <path d="M7 5v4M5 7h4M10.4 10.4L14 14" />
    </svg>
  )
}

export function ZoomOut({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <circle cx="7" cy="7" r="4.5" />
      <path d="M5 7h4M10.4 10.4L14 14" />
    </svg>
  )
}

/** Day / night stock. A page half-inked. */
export function Stock({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <circle cx="8" cy="8" r="5.5" />
      <path d="M8 2.5a5.5 5.5 0 010 11z" fill="currentColor" stroke="none" />
    </svg>
  )
}

export function Trash({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <path d="M2.5 4h11M6 4V2.5h4V4M4 4l.7 9.5h6.6L12 4M6.6 6.5v5M9.4 6.5v5" />
    </svg>
  )
}

export function External({ size = 16, className }: MarkProps) {
  return (
    <svg {...base(size)} className={className}>
      <path d="M7 3H3v10h10V9M9.5 2.5H14V7M14 2.5L7.5 9" />
    </svg>
  )
}

const METHOD_MARKS = {
  dense: { Glyph: DenseMark, label: 'Dense' },
  bm25: { Glyph: LexicalMark, label: 'BM25' },
  graph: { Glyph: GraphMark, label: 'Graph' },
} as const

/**
 * The retrieval-path mark.
 *
 * Carries a drawn glyph AND its name: which path found a source is real
 * information, so it must survive being read in greyscale or by a screen
 * reader. Colour alone would not.
 */
export function MethodMark({ method }: { method: keyof typeof METHOD_MARKS }) {
  const entry = METHOD_MARKS[method]
  if (!entry) return null
  const { Glyph, label } = entry
  return (
    <span className={`mark${method === 'graph' ? ' mark--graph' : ''}`}>
      <Glyph size={8} className="mark__glyph" />
      {label}
    </span>
  )
}
