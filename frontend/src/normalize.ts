/**
 * Answer normalisation.
 *
 * Models do not all cite the way they were asked to. gpt-oss emits OpenAI's
 * internal `【8†source】` marker regardless of the prompt, and Claude sometimes
 * writes `[Source 8]`. All of them mean the same thing: evidence item 8. Left
 * alone they render as literal junk and, worse, the citation parser finds no
 * markers at all — so an answer with nineteen citations shows three sources.
 *
 * Applied at render time rather than after the stream ends, because the whole
 * accumulated string is re-rendered on every token anyway; a marker split
 * across two chunks resolves itself on the next one.
 */

/** `【8†source】`, `【8:1†text】`, and the bare `【8】` → `[8]`.
 *  The dagger section is optional: gpt-oss emits it on some turns and omits it
 *  on others, and a marker left unconverted is a source that never lights up. */
const CJK_CITATION = /【(\d{1,3})(?:[:\d]*)?(?:†[^】]*)?】/g

/** `[Source 8]`, `[source: 8]`, `[Ref 8]` → `[8]`. */
const WORDY_CITATION = /\[(?:source|ref|reference)s?:?\s*(\d{1,3})\]/gi

/** `[3, 4]` and `[3,4]` → `[3][4]`, so each marker is separately clickable. */
const GROUPED_CITATION = /\[(\d{1,3}(?:\s*,\s*\d{1,3})+)\]/g

/**
 * A list item glued to the paragraph above it.
 *
 * CommonMark needs a blank line before a list that follows a paragraph, and
 * models routinely omit it, so the bullets render as literal asterisks mid
 * sentence. Only fires when the previous line is prose, never inside a list
 * that is already correctly formed.
 */
const TIGHT_LIST = /([^\n])\n([ \t]*(?:[*+-]|\d{1,2}[.)])\s+)/g

export function normalizeAnswer(text: string): string {
  if (!text) return text

  let out = text
    .replace(CJK_CITATION, '[$1]')
    .replace(WORDY_CITATION, '[$1]')
    .replace(GROUPED_CITATION, (_match, group: string) =>
      group.split(',').map((n) => `[${n.trim()}]`).join(''))

  // Run twice: consecutive list items only gain their separator one pass at a
  // time, because each match consumes the newline it needed to see.
  out = out.replace(TIGHT_LIST, '$1\n\n$2').replace(TIGHT_LIST, '$1\n\n$2')

  return out
}

/** Every distinct citation marker in an answer, in the order it appears. */
export function citedMarkers(text: string): number[] {
  const seen: number[] = []
  for (const match of normalizeAnswer(text).matchAll(/\[(\d{1,3})\]/g)) {
    const marker = Number(match[1])
    if (!seen.includes(marker)) seen.push(marker)
  }
  return seen
}
