import assert from 'node:assert/strict'
import test from 'node:test'
import { kvBudget, poolMiB, positions } from '../.vitepress/theme/components/kvBudget.mjs'

const example = { requests: 8, pageSize: 16, prefix: 2048, reserve: 251 }

test('the 4 GiB pool fits the worked batch only with shared pages', () => {
  assert.deepEqual(kvBudget(example), {
    sharedMiB: 256, privateMiB: 2064, growthMiB: 240,
    totalMiB: 2560, unsharedMiB: 4352, maxRequests: 13,
  })
  const cold = kvBudget({ ...example, prefix: 0 })
  assert.equal(cold.totalMiB - cold.growthMiB, 4112)
  assert.equal(cold.maxRequests, 7)
})

test('the nineteenth shared page is the first that admits the eighth request', () => {
  const before = kvBudget({ ...example, prefix: 303 })
  const after = kvBudget({ ...example, prefix: 304 })
  assert.equal(before.totalMiB, 4100)
  assert.equal(before.maxRequests, 7)
  assert.equal(after.totalMiB, 4086)
  assert.equal(after.maxRequests, 8)
})

test('incomplete prefix pages remain private and the tail absorbs growth first', () => {
  const model = overrides => kvBudget({ ...example, ...overrides })
  assert.equal(model({ prefix: 2047 }).totalMiB, 2560 + 7 * 2)
  assert.equal(model({ reserve: 11 }).growthMiB, 0)
  assert.equal(model({ reserve: 12 }).growthMiB, 16)
  assert.equal(model({ reserve: 252 }).totalMiB, 2576)
})

test('capacity admits exactly the last fitting request across page and prefix boundaries', () => {
  for (const pageSize of [8, 16, 32, 64]) {
    for (const prefix of [0, pageSize - 1, pageSize, positions - 1, positions]) {
      for (const reserve of [0, 1, 251, 2048]) {
        const run = requests => kvBudget({ pageSize, prefix, reserve, requests })
        const one = run(1)
        assert.equal(one.totalMiB, one.unsharedMiB)
        const last = run(one.maxRequests)
        assert.equal(last.sharedMiB + last.privateMiB + last.growthMiB, last.totalMiB)
        assert.ok(last.totalMiB <= poolMiB)
        assert.ok(run(one.maxRequests + 1).totalMiB > poolMiB)
      }
    }
  }
})
