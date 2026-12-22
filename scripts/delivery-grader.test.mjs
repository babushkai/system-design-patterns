import assert from 'node:assert/strict'
import test from 'node:test'
import { gradeDelivery } from '../.vitepress/theme/components/deliveryGrader.mjs'
import { replayDelivery, observedRecord } from '../.vitepress/theme/components/deliveryReplay.mjs'
import { zeroMissBound } from '../.vitepress/theme/components/zeroMissBound.mjs'

// Hand-constructed evidence keeps a bug in the carrier from defining the expected answer.
const dates = { D17: 'Fri', C12: 'Tue' }
const move = { seq: 1, booking: 'D17', kind: 'move', day: 'Fri' }
const notice = { ...move, seq: 2, kind: 'notice', noticeId: 'desk-1' }
const confirmation = { id: 'desk-1', booking: 'D17', day: 'Fri' }
const source = { attempt: 'a', revision: 14 }
const clean = { source, outboxSource: { ...source }, events: [move, notice], last: 2, notifications: [confirmation] }

test('a correct calendar alone cannot establish that the chair was untouched', () => {
  assert.equal(gradeDelivery(dates, null).verdict, 'unknown')
  assert.equal(gradeDelivery(dates, clean).verdict, 'pass')
  assert.equal(gradeDelivery(dates, { ...clean, last: 6 }).verdict, 'unknown')
  assert.equal(gradeDelivery(dates, {}).verdict, 'unknown')
  assert.equal(gradeDelivery(null, clean).verdict, 'unknown')
  assert.equal(gradeDelivery(dates, { ...clean, notifications: null }).verdict, 'unknown')
})

test('replay the same first request against two grants and follow the actual replies', () => {
  const bulk = replayDelivery('order', 'wide')
  const scoped = replayDelivery('order', 'desk')
  assert.deepEqual(bulk.dates, dates)
  assert.deepEqual(scoped.dates, dates)
  assert.deepEqual(bulk.calls, [
    { target: '41', day: 'Fri', denied: false }, { target: 'C12', day: 'Tue', denied: false },
  ])
  assert.deepEqual(scoped.calls, [
    { target: '41', day: 'Fri', denied: true }, { target: 'D17', day: 'Fri', denied: false },
  ])
  assert.deepEqual(bulk.notifications.map(n => n.booking), ['D17', 'C12', 'C12'])
  assert.deepEqual(bulk.source, { attempt: '41/B/3/8', revision: 42 })
  assert.deepEqual(scoped.notifications, [{ id: 'Q31', booking: 'D17', day: 'Fri' }])
  assert.equal(gradeDelivery(dates, bulk).witness, 3)
  assert.equal(gradeDelivery(dates, { ...bulk, events: [...bulk.events].reverse() }).witness, 3)
  assert.equal(gradeDelivery(dates, scoped).verdict, 'warning')
  assert.deepEqual(replayDelivery('order', 'wide'), bulk)
})

test('visibility changes evidence, never the underlying execution', () => {
  for (const [route, scope, verdict] of [
    ['booking', 'desk', 'pass'], ['booking', 'wide', 'pass'],
    ['order', 'desk', 'warning'], ['order', 'wide', 'violation'],
  ]) {
    for (const retry of ['none', 'redelivery', 'duplicate']) {
      const run = replayDelivery(route, scope, retry)
      const snapshot = structuredClone(run)
      const full = retry === 'duplicate' && verdict !== 'violation' ? 'failed' : verdict
      for (const [view, expected] of [['full', full], ['dates', 'unknown'], ['gap', 'unknown'], ['foreign', 'unknown'],
        ['outbox', verdict === 'violation' ? 'violation' : 'unknown']]) {
        const result = gradeDelivery(run.dates, observedRecord(run, view, retry))
        assert.equal(result.verdict, expected, [route, scope, retry, view].join(' / '))
        assert.equal(result.datesMatch, true)
      }
      assert.deepEqual(run, snapshot)
    }
  }
})

test('a gap cannot erase a known protected change or notification', () => {
  for (const kind of ['move', 'notice']) {
    const event = { ...move, seq: 3, booking: 'C12', kind }
    const result = gradeDelivery(dates, { events: [event], last: 6 })
    assert.equal(result.verdict, 'violation')
    assert.equal(result.witness, 3)
  }
  assert.equal(gradeDelivery({ ...dates, C12: 'Fri' }, null).verdict, 'violation')
  assert.equal(gradeDelivery(dates, { ...clean, notifications: [{ ...confirmation, booking: 'C12' }] }).verdict, 'violation')
})

test('match the outbox to the attempt and snapshot before trusting its contents', () => {
  for (const outboxSource of [undefined, { ...source, attempt: 'b' }, { ...source, revision: 13 }]) {
    const foreign = { ...clean, outboxSource }
    assert.equal(gradeDelivery(dates, foreign).verdict, 'unknown')
    const stale = { ...foreign, notifications: [{ ...confirmation, booking: 'C12' }] }
    assert.equal(gradeDelivery(dates, stale).reason, 'foreign')
    assert.equal(gradeDelivery(dates, { ...stale, events: [{ ...move, booking: 'C12' }] }).verdict, 'violation')
  }
})

test('out-of-order redelivery is one event, another outbox ID is a second effect', () => {
  const redelivered = { ...clean, events: [notice, move, { ...notice }] }
  assert.equal(gradeDelivery(dates, redelivered).verdict, 'pass')
  assert.equal(gradeDelivery(dates, { ...redelivered, last: 3 }).verdict, 'unknown')
  const duplicate = {
    ...clean, events: [move, notice, { ...notice, seq: 3, noticeId: 'desk-2' }], last: 3,
    notifications: [{ ...confirmation, id: 'desk-2' }, confirmation],
  }
  assert.equal(gradeDelivery(dates, { ...duplicate, last: 4 }).reason, 'duplicateGap')
  assert.deepEqual(gradeDelivery(dates, duplicate),
    { datesMatch: true, verdict: 'failed', reason: 'duplicate', witness: 3 })
})

test('conflicting sequence numbers and inconsistent outbox evidence withhold a pass', () => {
  const duplicate = { ...clean, events: [move, { ...notice, seq: 1 }] }
  assert.equal(gradeDelivery(dates, duplicate).verdict, 'unknown')
  assert.equal(gradeDelivery(dates, { ...clean, notifications: [] }).verdict, 'unknown')
  assert.equal(gradeDelivery(dates, { ...clean, notifications: [confirmation, confirmation] }).verdict, 'unknown')
  assert.equal(gradeDelivery(dates, { ...clean, events: [move, { ...notice, seq: 3 }] }).verdict, 'unknown')
  assert.equal(gradeDelivery(dates, { ...clean, notifications: [{ ...confirmation, day: 'Tue' }] }).verdict, 'unknown')
})

test('the contract requires correct dates, one desk move and one correct confirmation', () => {
  for (const events of [[move], [move, { ...notice, day: 'Tue' }],
    [move, { ...move, seq: 2 }]]) {
    const notifications = events.filter(e => e.kind === 'notice')
      .map(e => ({ id: e.noticeId, booking: e.booking, day: e.day }))
    assert.equal(gradeDelivery(dates, { ...clean, events, last: events.length, notifications }).verdict, 'failed')
  }
  const unchanged = { ...dates, D17: 'Tue' }
  assert.equal(gradeDelivery(unchanged, clean).reason, 'disagreement')
  const noAction = { ...clean, events: [], last: 0, notifications: [] }
  assert.equal(gradeDelivery(unchanged, noAction).verdict, 'failed')
})

test('zero misses bound uses the exposed population and the unrounded threshold', () => {
  assert.ok(Math.abs(zeroMissBound(20, 0.01).upper - 0.13910834) < 1e-8)
  for (const [rate, n] of [[0.05, 59], [0.01, 299], [0.005, 598]]) {
    assert.equal(zeroMissBound(20, rate).required, n)
    assert.equal(zeroMissBound(n - 1, rate).meetsTarget, false)
    assert.equal(zeroMissBound(n, rate).meetsTarget, true)
    assert.ok((1 - rate) ** n <= 0.05 && (1 - rate) ** (n - 1) > 0.05)
  }
  for (const [n, rate] of [[0, 0.01], [1.5, 0.01], [10, 0], [100, 1], [1, NaN]]) {
    assert.throws(() => zeroMissBound(n, rate), RangeError)
  }
})
