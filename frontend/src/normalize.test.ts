/**
 * Citation normalisation check.
 *
 *   npm test
 *
 * The only thing worth pinning here: every marker shape the models actually
 * emit has to survive as a clickable `[n]`, because a marker that slips through
 * unconverted is a source the reader can never open.
 */

import assert from 'node:assert/strict'
import { citedMarkers, normalizeAnswer } from './normalize.ts'

const cases: [string, string][] = [
  ['already correct', 'Anthropic built Claude [1].'],
  ['bare CJK', 'Anthropic built Claude 【1】.'],
  ['CJK with dagger', 'Anthropic built Claude 【1†source】.'],
  ['CJK with locator', 'Anthropic built Claude 【1:0†text】.'],
  ['wordy', 'Anthropic built Claude [Source 1].'],
]

for (const [label, input] of cases) {
  assert.equal(normalizeAnswer(input), 'Anthropic built Claude [1].', label)
  assert.deepEqual(citedMarkers(input), [1], label)
}

// A group must split, so each marker is separately clickable.
assert.equal(normalizeAnswer('Both agree [3, 4].'), 'Both agree [3][4].')
assert.deepEqual(citedMarkers('Both agree [3, 4].'), [3, 4])

// A list glued to the paragraph above it needs its blank line back.
assert.equal(normalizeAnswer('Reasons:\n- one\n- two'), 'Reasons:\n\n- one\n\n- two')

// Not a citation: a bare number in prose must be left alone.
assert.equal(normalizeAnswer('There were 12 models.'), 'There were 12 models.')
assert.deepEqual(citedMarkers('There were 12 models.'), [])

console.log(`ok — ${cases.length + 4} assertions`)
