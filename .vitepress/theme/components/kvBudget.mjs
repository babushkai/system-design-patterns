// One BF16 GQA pool. Only complete prefix pages can share storage.
export const poolMiB = 4096
export const positions = 4101

export function kvBudget({ requests, pageSize, prefix, reserve }) {
  const pageMiB = pageSize / 8 // 128 KiB per position across 32 layers
  const slots = Math.floor(poolMiB / pageMiB)
  const shared = Math.floor(prefix / pageSize)
  const current = Math.ceil(positions / pageSize)
  const limit = Math.ceil((positions + reserve) / pageSize)
  const perRequest = limit - shared
  return {
    sharedMiB: shared * pageMiB,
    privateMiB: requests * (current - shared) * pageMiB,
    growthMiB: requests * (limit - current) * pageMiB,
    totalMiB: (shared + requests * perRequest) * pageMiB,
    unsharedMiB: requests * limit * pageMiB,
    maxRequests: Math.floor((slots - shared) / perRequest),
  }
}
