import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  gramExample, prefillExample, promptLength, iterationBudget,
  groupExample, groupSizes, rolloutBudget,
} from '../.vitepress/theme/components/llmExamples.mjs'
import { plateFor } from './diagram-id.mjs'

const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-10, a + ' != ' + b)

test('translated LLM examples retain the equations, code, controls, figures and solutions', () => {
  const read = file => readFileSync(new URL('../' + file, import.meta.url), 'utf8')
  const { parts } = JSON.parse(read('book.manifest.json'))
  const sections = ['23-llm-architecture', '24-llm-training', '25-inference-runtime']

  // Compare block types in reading order. Captions, comments and notation may be translated.
  function examples(path) {
    const blocks = []
    let inSolution = false
    const pattern = /^```(\w+)\n([\s\S]*?)^```$|^\$\$\n[\s\S]*?^\$\$$|^<(\w+) \/>$|^::: details (.+)$|^:::$/gm
    for (const [block, language, source, control, summary] of read(path).matchAll(pattern)) {
      if (summary || block === ':::') {
        assert.equal(inSolution, !summary, `${path} has unmatched solution markers`)
        inSolution = Boolean(summary)
        blocks.push(summary ? 'solution' : 'end solution')
        continue
      }
      const plate = language === 'mermaid' && plateFor(source)
      if (plate?.customLayout) {
        assert.ok(plate.title, `${path} needs a figure title`)
        assert.equal(plate.name.startsWith('ja-'), path.startsWith('ja/'), path)
        blocks.push('illustration')
      } else {
        blocks.push(language ?? control ?? 'equation')
      }
    }
    assert.ok(!inSolution && blocks.includes('solution'), `${path} needs a complete solution`)
    return blocks
  }

  for (const part of parts.filter(p => sections.includes(p.dir))) {
    for (const { route } of part.chapters) {
      assert.deepEqual(examples('ja/' + route + '.md'), examples(route + '.md'), route)
    }
  }
})

test('both Gram matrices recover the worked spectrum and the dependent row', () => {
  const { tokens, features, major, minor, stableRank } = gramExample(2)
  assert.deepEqual(tokens, [[1, 0, 1], [0, 4, 4], [1, 4, 5]])
  assert.deepEqual(features, [[2, 2], [2, 8]])
  near(major, 5 + Math.sqrt(13))
  near(minor, 5 - Math.sqrt(13))
  near(stableRank, 10 / major)
})

test('the two nonzero eigenvalues track the trace and determinant until rank drops', () => {
  for (let tick = 0; tick <= 40; ++tick) {
    const b = tick / 10
    const { rank, tokens, features, major, minor, stableRank, discardedFraction } = gramExample(b)
    near(major + minor, tokens.reduce((sum, row, i) => sum + row[i], 0))
    near(major * minor, features[0][0] * features[1][1] - features[0][1] ** 2)
    assert.equal(rank, b === 0 ? 1 : 2)
    assert.ok(stableRank >= 1 && stableRank <= rank)
    near(discardedFraction, 1 - 1 / stableRank)
  }
  assert.equal(gramExample(0).minor, 0)
})

test('warm and cold prefill produce the per-head counts from the chapter', () => {
  const cold = prefillExample(0, 0)
  assert.deepEqual(cold.chunks.map(c => c.pairs), [131328, 393472, 655616, 917760])
  assert.equal(cold.pairs, 2098176)
  assert.equal(prefillExample(1536, 0).pairs, 917760)
  assert.deepEqual(prefillExample(1536, 64).chunks.map(c => c.size), [448, 64])
  assert.deepEqual(prefillExample(1536, 0).chunks.map(c => c.size), [512])
  assert.deepEqual(prefillExample(0, 64).chunks.map(c => c.size), [448, 448, 448, 448, 256])
  assert.equal(prefillExample(2048, 0).reused, 2032)
  assert.equal(prefillExample(2048, 0).chunks[0].size, 16)
})

test('chunking visits each uncached position once and preserves its causal triangle', () => {
  const triangle = n => n * (n + 1) / 2
  for (const match of [0, 15, 16, 1024, 2047, 2048]) {
    for (const active of [0, 64, 256, 480, 511]) {
      const plan = prefillExample(match, active)
      let next = plan.reused
      for (const chunk of plan.chunks) {
        assert.equal(chunk.start, next)
        assert.ok(chunk.size + active <= iterationBudget)
        next += chunk.size
      }
      assert.equal(next, promptLength)
      assert.equal(plan.pairs + triangle(plan.reused), triangle(promptLength))
    }
    assert.deepEqual(prefillExample(match, iterationBudget).chunks, [])
  }
})

test('mixed rewards vanish at either extreme and cost extra prompts at fixed budget', () => {
  for (const size of groupSizes) {
    for (const p of [0, 0.01, 0.2, 0.5, 0.99, 1]) {
      const group = groupExample(p, size)
      near(group.failures + group.mixed + group.successes, 1)
      near(group.mixed, groupExample(1 - p, size).mixed)
      assert.equal(group.prompts * size, rolloutBudget)
      assert.ok(group.informative >= 0 && group.informative <= group.prompts)
      if (p === 0 || p === 1) assert.equal(group.informative, 0)
    }
  }
  assert.equal(groupExample(0.5, 4).mixed, 0.875)
  assert.equal(groupExample(0.5, 4).informative, 224)
  assert.equal(groupExample(0.5, 8).informative, 127)
  near(groupExample(0.01, 4).mixed, 0.03940398)
})
