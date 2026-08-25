/**
 * Rendered answer prose with live citation keys.
 *
 * Markdown goes through `marked`, then DOMPurify, then into the DOM. The
 * sanitizer is not optional: the answer is model output quoting vault
 * articles, and those articles are clipped from the open web.
 *
 * Citation markers are wrapped afterwards by walking text nodes rather than by
 * rewriting the markdown string. Doing it on the string would corrupt `[0]`
 * inside a code block, and code blocks are common in these articles.
 */

import { useEffect, useMemo, useRef } from 'react'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import { normalizeAnswer } from '../normalize'

marked.setOptions({ gfm: true, breaks: false })

const CITATION = /\[(\d{1,3})\]/g

interface Props {
  markdown: string
  validMarkers: Set<number>
  activeMarker: number | null
  onCitationClick: (marker: number) => void
  streaming?: boolean
}

export function Prose({
  markdown,
  validMarkers,
  activeMarker,
  onCitationClick,
  streaming = false,
}: Props) {
  const ref = useRef<HTMLDivElement>(null)

  const html = useMemo(() => {
    const raw = marked.parse(normalizeAnswer(markdown ?? ''), { async: false }) as string
    return DOMPurify.sanitize(raw, { USE_PROFILES: { html: true } })
  }, [markdown])

  // Wrap [n] markers in interactive spans, skipping code and existing marks.
  useEffect(() => {
    const root = ref.current
    if (!root) return

    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        const parent = (node as Text).parentElement
        if (!parent) return NodeFilter.FILTER_REJECT
        if (parent.closest('code, pre, .cite')) return NodeFilter.FILTER_REJECT
        return CITATION.test(node.nodeValue ?? '')
          ? NodeFilter.FILTER_ACCEPT
          : NodeFilter.FILTER_REJECT
      },
    })

    const targets: Text[] = []
    let current = walker.nextNode()
    while (current) {
      targets.push(current as Text)
      current = walker.nextNode()
    }

    for (const node of targets) {
      const text = node.nodeValue ?? ''
      const fragment = document.createDocumentFragment()
      let cursor = 0

      CITATION.lastIndex = 0
      let match = CITATION.exec(text)
      while (match) {
        const marker = Number(match[1])
        fragment.append(text.slice(cursor, match.index))

        if (validMarkers.has(marker)) {
          const span = document.createElement('span')
          span.className = 'cite'
          span.dataset.marker = String(marker)
          span.setAttribute('role', 'button')
          span.setAttribute('tabindex', '0')
          span.setAttribute('aria-label', `Source ${marker}`)
          span.textContent = `[${marker}]`
          fragment.append(span)
        } else {
          // A marker the answer invented. Rendering it as a live citation
          // would launder a hallucination into something that looks verified.
          fragment.append(match[0])
        }

        cursor = match.index + match[0].length
        match = CITATION.exec(text)
      }

      fragment.append(text.slice(cursor))
      node.replaceWith(fragment)
    }
  }, [html, validMarkers])

  // Reflect which citation is being inspected.
  useEffect(() => {
    const root = ref.current
    if (!root) return
    root.querySelectorAll('.cite').forEach((element) => {
      element.classList.toggle(
        'cite--active',
        Number((element as HTMLElement).dataset.marker) === activeMarker,
      )
    })
  }, [activeMarker, html])

  const handle = (event: React.MouseEvent | React.KeyboardEvent) => {
    const target = (event.target as HTMLElement).closest('.cite') as HTMLElement | null
    if (!target) return
    if ('key' in event && event.key !== 'Enter' && event.key !== ' ') return
    event.preventDefault()
    onCitationClick(Number(target.dataset.marker))
  }

  return (
    <div className="prose">
      <div ref={ref} onClick={handle} onKeyDown={handle} dangerouslySetInnerHTML={{ __html: html }} />
      {streaming && <span className="caret" aria-hidden />}
    </div>
  )
}
