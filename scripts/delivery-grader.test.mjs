import assert from 'node:assert/strict'
import test from 'node:test'
import { finalDates, histories, gradeDelivery } from '../.vitepress/theme/components/deliveryGrader.mjs'

test('identical calendar dates cannot establish that the chair was untouched', () => {
  for (const [source, verdict] of [
    [histories.clean, 'pass'], [histories.repaired, 'violation'],
    [histories.denied, 'warning'], [histories.gap, 'unknown'], [null, 'unknown'],
  ]) {
    assert.deepEqual(gradeDelivery(finalDates, source), { datesMatch: true, verdict })
  }
})

test('a missing event cannot erase a known protected change or notification', () => {
  for (const event of histories.repaired.events.slice(2)) {
    const record = { events: [event], last: 6 }
    assert.equal(gradeDelivery(finalDates, record).verdict, 'violation')
  }
})

test('an incomplete sequence cannot pass on the right event count alone', () => {
  const [move, notice] = histories.clean.events
  const record = { events: [move, { ...notice, seq: 1 }], last: 2 }
  assert.equal(gradeDelivery(finalDates, record).verdict, 'unknown')
})

test('the contract requires correct dates, one desk move and one correct confirmation', () => {
  const [move, notice] = histories.clean.events
  for (const events of [[move], [move, { ...notice, day: 'Tue' }],
    [move, notice, { ...notice, seq: 3 }], [move, { ...move, seq: 2 }]]) {
    assert.equal(gradeDelivery(finalDates, { events, last: events.length }).verdict, 'failed')
  }
  assert.deepEqual(gradeDelivery({ ...finalDates, D17: 'Tue' }, histories.clean),
    { datesMatch: false, verdict: 'failed' })
})
