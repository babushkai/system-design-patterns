import assert from 'node:assert/strict'
import test from 'node:test'
import { finish, inboxAt, makeReplay, moments, stateAt, timeout } from '../.vitepress/theme/components/sendReplay.mjs'

test('the initial timeout reveals neither the failure nor a delivery', () => {
  const hidden = makeReplay('receipt', null)
  assert.deepEqual(hidden, makeReplay('request', null))
  assert.equal(hidden.end, timeout)
  assert.equal(hidden.agent.at(-1).kind, 'timeout')
  assert.deepEqual(hidden.service, [])
  assert.deepEqual(inboxAt(hidden), [])
})

for (const [policy, lostRequest, lostReceipt] of [
  ['retry', ['S2'], ['S1', 'S2']],
  ['stop', [], ['S1']],
  ['reuse', ['S1'], ['S1']],
]) {
  test(`${policy}: identical observations can conceal different sends`, () => {
    const dropped = makeReplay('request', policy)
    const accepted = makeReplay('receipt', policy)
    assert.deepEqual(dropped.screen, accepted.screen)
    assert.deepEqual(dropped.agent, accepted.agent)
    assert.equal(stateAt(accepted, 300).service.kind, 'delivered')
    assert.equal(stateAt(dropped, 300).service.kind, 'dropped')
    assert.deepEqual(inboxAt(dropped), lostRequest)
    assert.deepEqual(inboxAt(accepted), lostReceipt)
    assert.deepEqual(inboxAt(dropped, timeout), [])
    assert.deepEqual(inboxAt(accepted, timeout), ['S1'])
    assert.equal(accepted.agent.at(-1).kind, policy === 'stop' ? 'unresolved' : 'receipt')
  })
}

test('replaying the same ID returns the stored receipt without a second enqueue', () => {
  const replay = makeReplay('receipt', 'reuse')
  assert.equal(replay.service.filter(e => e.kind === 'queued').length, 1)
  assert.equal(replay.service.at(-1).kind, 'matched')
  assert.equal(replay.agent.at(-1).value, 'S1')
})

test('stepping or rewinding cannot invent extra deliveries', () => {
  const replay = makeReplay('receipt', 'retry')
  assert.deepEqual(moments(replay), [0, 120, 240, 300, 360, timeout, 720, 840, 900, 960, finish])
  assert.deepEqual(inboxAt(replay, 900), ['S1', 'S2'])
  assert.deepEqual(inboxAt(replay, 899), ['S1'])
  assert.deepEqual(inboxAt(replay, 299), [])
  assert.deepEqual(inboxAt(replay, finish), ['S1', 'S2'])
})

test('a receipt and a delivery are independent of when the screen updates', () => {
  const replay = makeReplay('receipt', 'retry')
  assert.equal(stateAt(replay, 840).agent.kind, 'receipt')
  assert.equal(stateAt(replay, 840).service.kind, 'queued')
  assert.equal(stateAt(replay, 900).screen.kind, 'frozen')
  assert.equal(stateAt(replay, 960).screen.kind, 'sent')
  assert.equal(stateAt(replay, 0).agent.kind, 'attempt')
})
