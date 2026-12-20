// A fixed message, one timeout and an otherwise reliable retry. All times are simulated.
export const timeout = 600
export const finish = 1200

const event = (at, kind, value = '') => ({ at, kind, value })

// A missing policy is the reader's initial view. No hidden event or count is exposed.
/**
 * @param {'request' | 'receipt'} failure
 * @param {'retry' | 'stop' | 'reuse' | null} policy
 */
export function makeReplay(failure, policy) {
  const screen = [event(0, 'sending'), event(240, 'frozen')]
  const agent = [event(0, 'attempt', 'S1'), event(360, 'waiting')]
  if (!policy) {
    agent.push(event(timeout, 'timeout'))
    return { screen, agent, service: [], end: timeout }
  }

  // The service remembers the first acceptance of a send ID across both requests.
  // A repeat returns that receipt without putting a second message in the queue.
  const accepted = new Set()
  const service = [event(0, 'transit')]
  function receive(at, id) {
    if (accepted.has(id)) {
      service.push(event(at, 'matched', id))
    } else {
      accepted.add(id)
      service.push(event(at, 'queued', id), event(at + 180, 'delivered', id))
    }
  }

  if (failure === 'request') service.push(event(120, 'dropped'))
  else receive(120, 'S1') // The original receipt never reaches the agent.

  if (policy === 'stop') {
    agent.push(event(timeout, 'unresolved'))
  } else {
    const id = policy === 'reuse' ? 'S1' : 'S2'
    agent.push(event(timeout, 'retry', id), event(timeout + 240, 'receipt', id))
    receive(timeout + 120, id)
    screen.push(event(timeout + 360, 'sent'))
  }
  return { screen, agent, service, end: finish }
}

// Derive the visible state from the clock, even after jumping backward or switching runs.
export function stateAt(replay, time) {
  const latest = events => events.filter(e => e.at <= time).at(-1)
  return {
    screen: latest(replay.screen),
    agent: latest(replay.agent),
    service: latest(replay.service),
  }
}

// All lanes share this clock. Collapse simultaneous events into a single step.
export function moments(replay) {
  const events = [...replay.screen, ...replay.agent, ...replay.service]
  return [...new Set([...events.map(e => e.at), replay.end])].sort((a, b) => a - b)
}

export function inboxAt(replay, time = replay.end) {
  return replay.service.filter(e => e.kind === 'delivered' && e.at <= time).map(e => e.value)
}
