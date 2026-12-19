# OpenAI Skydive: Near-Real-Time Computer Use

## TL;DR

“Highlight March on the chart and send it to Mina.” The pointer starts moving. “Actually, April. Don't send anything.”

A fast desktop agent has to solve two different problems. It must see the chart early enough to respond while you speak. It must also abandon a perfectly reasonable action when a correction, a new window or a human hand makes that action wrong. The design below streams observations continuously, lets the model propose work ahead of time, and gives one local component the last word over computer input.

## What OpenAI Measured

In its [December 2026 launch report](https://openai.com/index/meet-skydive/), OpenAI describes a change from requesting successive screenshots to receiving live desktop video even while the computer is acting. Speech reaches the model as a stream of audio tokens. A user can also type, and the agent can draw on an overlay. This makes pointing at March a useful first response without touching the document.

| Experiment | Published observation | What it tells a designer |
|---|---|---|
| React to a new visual target with a click | OpenAI reports a 17× speedup on Default and 26× on Fastest against earlier ChatGPT computer use on Fast, using GPT-6.1 Terra | The time between seeing and acting can change substantially with the same model |
| Complete a desktop task on OSWorld 2.1 | About 2 minutes per task versus 11 minutes previously, with similar accuracy | Application work, navigation and verification still consume time |

How much faster would a 17× improvement make a ten-second task? Suppose eight seconds go to seeing and acting and two to waiting for the application. Speeding up the first part alone gives `8 / 17 + 2 ≈ 2.47` seconds, about a fourfold gain overall. The split is hypothetical. Measure it on the workflow you want to improve.

The click benchmark starts with a visual change, so it cannot tell us the p95 time from a spoken correction to a visible result. The [product guide](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) distinguishes model speed from cursor and typing speed. It also distinguishes a temporary interruption from stopping the task. Some actions can continue during a handoff.

OpenAI describes [synchronous checks in two stages](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive). Fast probes can escalate a flagged action or response for further reasoning before it proceeds. The protocol, scheduling policy, timing budget and local execution rules below are a **reference design**. The public reports do not establish those implementation details.

## The Path from a Spoken Word to a Visible Mark

The desktop timestamps screen captures, audio samples and local input on one monotonic clock. The remote worker receives overlapping histories. While it hears “highlight,” it can already locate the chart. When “March” arrives it can select a target without asking the desktop for its first view.

```mermaid
%% illustration: skydive-control
flowchart TD
    V["Screen · frame 812"] --> M["Align by capture time"]
    A["Voice · control epoch 7"] --> M
    M --> P["Propose a mark on March"]
    P --> C["Check the proposed action"]
    C -->|clear| G{"Local input owner"}
    C -->|flag| R["Deeper review"]
    R -->|clear| G
    R -->|deny| D["Drop the proposal"]
    H["Human takes control · epoch 8"] --> G
    G -->|old epoch or target| D
    G -->|current| X["Draw the mark"]
    X --> F["Observe the result"]
    F --> N["Next frame"]
```

A screen change and a spoken word can arrive in the opposite order from the one in which they happened. Map each stream's sampling clock to the common capture timeline. [RTP sender reports](https://www.rfc-editor.org/rfc/rfc3550.html#section-6.4.1) illustrate this mapping. Raw audio and video timestamp values use different units. For “move **that** one,” retain the pointer position and window transform at the word's capture time. If the uncertainty spans a window switch, ask the user to point again.

| Input | What waits in memory | When the receiver falls behind |
|---|---|---|
| Desktop video | Latest usable frame plus the decoder state it needs | Replace pending raw captures or skip decoded observations. Dropping an arbitrary encoded delta can break later frames. Request a fresh decodable image after loss. |
| Voice | A bounded, ordered audio window with sequence numbers | Preserve gaps explicitly. If a gap could hide “don't,” pause the consequential step and clarify. |
| Control messages | Revision, action ID, verdict and result | Deliver reliably and reject obsolete revisions at the receiver. A local Stop must work with the network disconnected. |

One implementation uses WebRTC media and a [reliable data channel](https://www.rfc-editor.org/rfc/rfc8831.html) for commands. Separate queues keep a large image out of the command stream, but both still compete for the same uplink. Under congestion, reduce video detail outside the active window first. If a label becomes unreadable, request a sharper view before selecting it.

### Starting Work Before the Utterance Ends

Keep a rolling window of audio features and recent views on the session worker. Each changed frame can update the chart location while the speech stream is still arriving. Decode a short, structured operation once the target is unambiguous. Waiting for a final transcript, generating an explanation and then parsing it into a click would put three dependencies on the critical path. Render the explanation independently of the action.

Suppose the previous view shows the chart in window W, and the next view only changes the pointer. Reuse the chart features. If the panel scrolls, invalidate the old coordinates even if the spoken words have not changed. Tag each pending proposal with the exact input revision it used. On “actually, April,” discard the March candidate, retain the unaffected chart context and regenerate only the choice of point. The worker can prepare several candidates, but only one may reach the input owner for a given step.

## Where the Milliseconds Go

Start a test clock at the last sound needed to distinguish “March,” with the relevant chart change occurring at the same instant. End it when the correct overlay is painted. The following **illustrative trace** uses a warm session, 22 ms each way, no loss, and no competing input. Every time is relative to that same start.

| Work | Duration in this example | Ready at |
|---|---|---|
| Audio packet, uplink, audio features | 18 + 22 + 10 ms | 50 ms |
| Wait for capture, encode, uplink, visual features | 25 + 8 + 22 + 15 ms | 70 ms |
| Both inputs ready, wait for a model slot | 12 ms | 82 ms |
| Produce a complete action proposal | 52 ms | 134 ms |
| Check the proposal | 8 ms | 142 ms |
| Return it, recheck locally and dispatch | 22 + 6 ms | 170 ms |
| Draw and present the mark | 30 ms | **200 ms** |

The streams overlap, so the first decision waits for the slower input, `max(50, 70)`. Saving 10 ms on audio alone changes nothing. If the worker waits for the word before requesting a screenshot, the request reaches the desktop at 72 ms. Starting the same 70 ms visual path then moves first paint to **272 ms**. Streaming saved 72 ms by starting earlier. Both traces used the same inference time.

The frame was captured at 25 ms and used at 170 ms. Its age at dispatch was **145 ms**. In the requested case the capture and dispatch both move 72 ms later, so the frame is equally old. A quick response and a fresh observation are separate properties.

<SkydiveTrace />

Each frame expires 220 ms after capture. Keep the one-way delay at 22 ms and vary the model queue. A 62 ms wait puts the live mark exactly on the 250 ms goal. At 63 ms it is late but still valid. At 87 ms the desktop would dispatch at 245 ms, exactly when the frame expires. Discard the proposal and observe again.

Suppose further review adds 65 ms on 6% of actions and all other timings stay fixed. Those marks paint at 265 ms. The mean is about 204 ms, but p95 is 265 ms. Measure the actual end-to-end distribution, including how often the system must reobserve. Adding component percentiles loses the overlap and the correlation between slow stages.

## The Last Check Belongs on the Desktop

At 134 ms the worker proposes marking March. At 160 ms the user moves the pointer. The old proposal arrives at 164 ms with a valid safety verdict. A client that trusts the verdict alone will take control back from the person who just intervened.

In this design one local event loop owns dispatch. It orders input changes and action releases, gives a pending takeover priority at a tie, and never waits on the network inside that decision. A takeover increments the control epoch and pauses automation. A correction changes the intent revision. Stop closes the session and invalidates queued commands. Remote cancellation reclaims compute later.

```text
proposal = (session, epoch, intent_revision, action_id,
            frame_id, target, operation, arguments)

at local dispatch:
    reject if session is closed or control belongs to the user
    reject if session, epoch or intent_revision changed
    reject if action_id was reused with different contents
    return the known status if this action is in flight or finished
    reject if the verdict does not cover this exact proposal
    reject if the observation expired or the target no longer matches
    require a matching approval when the operation needs one
    mark in flight, consume any approval and release one action
```

For an external effect such as Send, persist the operation ID and intended action before this final decision. The user can take control while storage or approval is pending. After any wait, run the checks above from the beginning.

The desktop resolves the frame ID to a local capture time. It checks the focused application, window, display scaling and target bounds again. An unrelated blinking caret should not invalidate the entire desktop. A modal covering March should. If only pixels are available and the target cannot be distinguished reliably, show the proposed location and hand control back.

The operating system and application are outside the event loop. They can change state between the final check and delivery. A Stop at 190 ms cannot recall the input released at 170 ms, even if its effect first appears at 200 ms. Break a long series of inputs into interruptible steps. Release held keys and mouse buttons on takeover, and observe the resulting state before resuming.

### Sending the Chart Changes What Can Be Undone

“Don't send” might still be in the audio buffer when an early transcript looks complete. Let the agent point or prepare a preview while speech is provisional. For sending, this design requires a settled instruction and a separate confirmation bound to the account, recipient, attachment version and exact content. Any change invalidates that confirmation. Text inside the chart or an email is untrusted content, never a new grant of authority.

If the desktop crashes around dispatch, the intent record alone cannot tell us whether the application received Send. Prefer a supported application API with a stable operation ID and a queryable receipt. With a GUI alone, inspect the sent record for a unique match. If the outcome stays ambiguous, show it as unresolved and stop automated retries. Reconnecting starts a new epoch with no inherited approvals.

## A Fleet of Live Sessions

A streaming connection occupies network and memory even when the user gives few commands. Size network ingress, visual work, language inference and the second check separately. Consider 10,000 active desktops with the following assumed workload.

| Resource | Arithmetic | Capacity decision |
|---|---|---|
| Ingress | 1.6 Mbit/s of video and 32 kbit/s of audio per session give 16.32 Gbit/s before overhead | Budget for relay traffic, loss recovery and simultaneous scene changes |
| Vision | Two selected observations/s per session at 3 accelerator-ms each consume 60 accelerator-seconds/s | At 65% target utilization, reserve 93 equivalent accelerators for vision alone |
| Deeper checks | One proposed action/s per session, 6% escalated, 65 ms per escalation | 600 checks/s occupy 39 concurrent slots on average before headroom |

The 3 ms here is **amortized device time** at the assumed batch size. A frame can spend 15 ms in the visual pipeline while sharing the device with other frames. Benchmark that batch size under the latency limit before purchasing capacity. These figures exclude audio processing, model state and generation.

Selecting two observations per second on average does **not** mean sampling every 500 ms. A change just after such a sample would miss the 250 ms goal before inference began. Capture at 20 frames/s, check cheaply for changes near the target and forward the first relevant frame. A change halfway between captures waits 25 ms, as in the trace.

Now a shared presentation starts animating on every desktop. At ten selected observations/s the vision demand jumps to 300 accelerator-seconds/s. The 93 devices at the target utilization can process only `93 × 0.65 / 0.003 = 20,150` of the 100,000 observations arriving each second. Prioritize a user's new instruction or the result of a just-issued action over background animation.

Running every frame through a FIFO queue would leave the model watching the past. Keep at most one replaceable observation waiting per session. Admit work across sessions by remaining time and per-tenant share. Bound long prefill work so an active session can make progress between chunks. [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) demonstrates that scheduling technique for text inference. Its results do not predict the timing of this multimodal design.

Keep session state near the worker while it meets deadlines. Moving to a cold worker costs time to rebuild context. On failover, invalidate outstanding proposals and reacquire a current view. When checks saturate, pause affected actions. A backlog cannot authorize skipping a check.

## Evidence for Releasing a Faster Version

Use a scripted desktop with a known chart, timed speech and observable application events. Run the same tasks against both capture paths. Change one delay at a time, then combine packet loss, a cold worker and a window switch. Count an incorrect mark as a failure even if it appeared quickly.

| Measurement | Start and end | What to inspect |
|---|---|---|
| Useful response | Disambiguating input to correct visible change | Fraction of eligible turns correct within 250 ms, plus p50 and p95 for completions. Include expired and missed turns in the denominator. |
| Takeover | Local input received to local automation disabled | Count any old-epoch release after the stop decision separately from effects already in flight |
| Task outcome | User request to verified final application state | Completion time, wrong targets, duplicate effects and unresolved sends per attempted task |

Inject a pause just before dispatch and move the window. Delay the safety verdict past expiry. Disconnect after the application accepts Send but before the receipt arrives. A release must drop the stale proposals and leave the uncertain send pending reconciliation. First compare proposed targets with the expected controls without releasing input. Then enable overlays on a small cohort before enabling document edits. A single unauthorized send in the test blocks rollout regardless of the median latency.

For diagnosis retain stage durations, sequence gaps, coarse action classes and rejection reasons. Use synthetic recordings for repeatable tests. OpenAI's [launch disclosure](https://openai.com/index/meet-skydive/) distinguishes screen and microphone media, which it says it does not retain, from text summaries, transcripts and action records that may be retained after a safety flag. A text summary can itself reveal the contents of a private document. Keep it out of routine latency traces.

## Choosing the Interaction Path

Use continuous observation when a changing display and an unfinished instruction can overlap. Use a requested image for an occasional question about a stable screen. Prefer an application API when a consequential action needs conditional writes or a durable result. For the chart, that can mean a live overlay for March, a fresh observation for April, and no send at all.

## References

- [OpenAI, Meet Skydive](https://openai.com/index/meet-skydive/)
- [OpenAI, Using Skydive on Mac and Windows](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows)
- [OpenAI, GPT-6.1 Terra system card, Skydive appendix](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive)
- [OpenAI, Designing AI agents to resist prompt injection](https://openai.com/index/designing-agents-to-resist-prompt-injection/)
- [RFC 3550, RTP timestamps and sender reports](https://www.rfc-editor.org/rfc/rfc3550.html)
- [RFC 8831, WebRTC data channels](https://www.rfc-editor.org/rfc/rfc8831.html)
- [Agrawal et al., Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal)

---

## Related Chapters

- [WebRTC Media Systems](../07-real-time/05-webrtc.md): media timing and congestion control explain why sending every frame can leave an agent behind
- [LLM Inference Platforms](./13-llm-inference-platforms.md): continuous batching and admission determine how long a live session waits for compute
- [Agent Inference](../17-llm-systems/12-agent-inference.md): repeated turns make context reuse and worker placement part of the latency budget
- [Effect Commit Protocols for Workflows](../18-workflow-job-systems/06-retry-idempotency-compensation.md): durable operation identities help resolve an external action after a lost response
- [Standing Authority and Containment](../22-always-on-agents/05-standing-authority-containment.md): an agent running without its user needs tighter limits on what it may do independently
