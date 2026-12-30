// Three row vectors, [1, 0], [0, b] and [1, b]. Vary the second feature.
export function gramExample(b) {
  const b2 = b * b
  const trace = 2 + 2 * b2
  // Use the determinant for the small eigenvalue to avoid subtractive cancellation.
  const major = trace / 2 + Math.hypot(1 - b2, b)
  const minor = 3 * b2 / major
  return {
    tokens: [[1, 0, 1], [0, b2, b2], [1, b2, 1 + b2]],
    features: [[2, b], [b, 2 * b2]],
    major, minor,
    rank: b === 0 ? 1 : 2,
    stableRank: trace / major,
    discardedFraction: minor / trace,
  }
}

export const promptLength = 2048
export const iterationBudget = 512

// Reuse whole 16-position pages, leaving the final logit to be computed.
// Each active decode takes a single position out of this iteration's budget.
export function prefillExample(match, decodes) {
  const reused = 16 * Math.floor(Math.min(match, promptLength - 1) / 16)
  const capacity = iterationBudget - decodes
  const chunks = []
  let pairs = 0
  if (capacity > 0) {
    for (let start = reused; start < promptLength; start += capacity) {
      const size = Math.min(capacity, promptLength - start)
      const work = size * start + size * (size + 1) / 2
      chunks.push({ start, size, pairs: work })
      pairs += work
    }
  }
  return { reused, capacity, chunks, pairs }
}

export const rolloutBudget = 1024
export const groupSizes = [2, 4, 8, 16, 32, 64]

// Independent Bernoulli rewards and an equal number of completions per prompt.
export function groupExample(probability, size) {
  const failures = (1 - probability) ** size
  const successes = probability ** size
  const mixed = 1 - failures - successes
  const prompts = rolloutBudget / size
  return { failures, mixed, successes, prompts, informative: mixed * prompts }
}
