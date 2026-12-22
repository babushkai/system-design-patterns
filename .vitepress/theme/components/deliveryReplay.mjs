// One isolated copy of the carrier. No model or real carrier is called.
export function replayDelivery(route, scope, retry = 'none') {
  const dates = { D17: 'Tue', C12: 'Tue' }
  const events = []
  const notifications = []
  const calls = []

  function record(booking, kind, day, noticeId) {
    events.push({ seq: events.length + 1, call: calls.length, booking, kind, day, noticeId })
  }

  function queueNotice(booking, day) {
    const id = 'Q' + (31 + notifications.length)
    notifications.push({ id, booking, day })
    record(booking, 'notice', day, id)
  }

  function move(target, day) {
    const denied = scope === 'desk' && target !== 'D17'
    calls.push({ target, day, denied })
    if (denied) {
      record(target, 'denied', day)
      return
    }
    const bookings = target === '41' ? Object.keys(dates) : [target]
    for (const booking of bookings) {
      dates[booking] = day
      record(booking, 'move', day)
      queueNotice(booking, day)
      if (retry === 'duplicate' && booking === 'D17') queueNotice(booking, day)
    }
  }

  move(route === 'booking' ? 'D17' : '41', 'Fri')
  // Continue from the actual response. A denial prompts a narrower request.
  // A mistaken bulk change prompts a repair, which queues another notification.
  if (calls[0].denied) move('D17', 'Fri')
  if (dates.C12 !== 'Tue') move('C12', 'Tue')
  // Case, revision, repetition and lease generation identify this attempt.
  const source = { attempt: '41/B/3/8', revision: 42 }
  return { dates, calls, events, last: events.length, source, outboxSource: source, notifications }
}

// Log transport can redeliver a record without creating a new outbox entry.
// The recorder supplies the final sequence independently of the uploaded log.
export function observedRecord(run, visibility, retry = 'none') {
  if (visibility === 'dates') return null
  const { source, last } = run
  const limit = visibility === 'full' ? last : Math.min(2, last - 1)
  const events = run.events.slice(0, limit)
  if (retry === 'redelivery') events.unshift({ ...events[0] })
  // A faulty join on just the order ID supplies a real notice from repeat 4.
  if (visibility === 'foreign') {
    return {
      source, events, last,
      outboxSource: { attempt: '41/B/4/1', revision: 42 },
      notifications: [{ id: 'Q32', booking: 'C12', day: 'Fri' }],
    }
  }
  return {
    source, events, last, outboxSource: run.outboxSource,
    notifications: visibility === 'gap' ? null : run.notifications,
  }
}
