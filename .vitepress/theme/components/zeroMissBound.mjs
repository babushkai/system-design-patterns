// Exact one-sided binomial bound after a fixed sample with no observed misses.
// The caller supplies independent, representative opportunities for a violation.
export function zeroMissBound(opportunities, targetRate) {
  if (!Number.isSafeInteger(opportunities) || opportunities < 1 ||
      !Number.isFinite(targetRate) || targetRate <= 0 || targetRate >= 1) {
    throw new RangeError('Expected positive trials and a target strictly between zero and one')
  }
  const logAlpha = Math.log(0.05)
  const upper = -Math.expm1(logAlpha / opportunities)
  const required = Math.ceil(logAlpha / Math.log1p(-targetRate))
  return { upper, required, meetsTarget: opportunities >= required }
}
