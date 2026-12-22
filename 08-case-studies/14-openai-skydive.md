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

### What Has to Fit in 52 ms

The model gets a slot at 82 ms. How can the worker have a complete proposal by 134 ms?

Suppose a visual encoder has already located the points in a chart. Give each visible candidate a short identifier scoped to that frame. The model can now emit a compact operation such as `mark(P4)`. The worker looks up the pair of frame and identifier, rejects unknown pairs and supplies the window and target bounds. P4 could mean March in frame 812 and April in frame 814. Generating every coordinate and a paragraph of explanation would keep the desktop waiting for more tokens.

An encoder that processes crops independently can reuse an unchanged crop while refreshing the surrounding layout. The transformer’s key-value (KV) cache has a different constraint. It can reuse entries for an identical input prefix. A new image early in that prefix can invalidate everything after it, even when most pixels match. [vLLM’s prefix cache](https://docs.vllm.ai/en/stable/design/prefix_caching/) illustrates how preceding blocks and image identity enter the lookup. Append new observations while the user is speaking. Rebuild a shorter prefix between steps.

For an illustrative nine-token operation, allow 16 ms from admission to the first token, eight more tokens at 4 ms each and 4 ms to validate and assemble the proposal. That gives `16 + 8 × 4 + 4 = 52 ms`. This excludes queueing and the safety check. Twenty extra tokens on this path would add 80 ms. Dispatch would move from 170 to 250 ms, five milliseconds **past the frame’s expiry**. Measure first-token delay and decode intervals separately on warm sessions and after a cache miss. An identical output length can hide a costly prefix rebuild.

## The Last Check Belongs on the Desktop

At 134 ms the worker proposes marking March. At 160 ms the user moves the pointer. The old proposal arrives at 164 ms with a valid safety verdict. A client that trusts the verdict alone will take control back from the person who just intervened.

In this design one local event loop owns dispatch. It orders input changes and action releases, gives a pending takeover priority at a tie, and never waits on the network inside that decision. A takeover increments the control epoch and pauses automation. A correction changes the intent revision. Stop closes the session and invalidates queued commands. Remote cancellation reclaims compute later.

For now, assume one worker serves the session. The desktop applies these checks to each proposal.

```text
proposal = (session, epoch, intent_revision, action_id,
            frame_id, target, operation, arguments, optional effect_id)

at local dispatch:
    reject if session is closed or control belongs to the user
    reject if disconnected or current permissions or instructions forbid the action
    reject if session, epoch or intent_revision changed
    reject if action_id was reused with different contents
    return the known status if this action is in flight or finished
    reject if a prior attempt for this effect_id is unresolved or complete
    reject if the verdict does not cover this exact proposal
    reject if the observation expired or the target no longer matches
    require a matching approval when the operation needs one
    mark in flight, consume any approval and release one action
```

For Send, give the intended message a stable `effect_id`. Each click gets its own `action_id`. Before releasing input, the desktop records the effect ID and a fingerprint of the confirmed message in its durable journal. Recheck everything after the write, since the user could have taken over while it was pending.

The desktop resolves the frame ID to a local capture time. It checks the focused application, window, display scaling and target bounds again. An unrelated blinking caret should not invalidate the entire desktop. A modal covering March should. If only pixels are available and the target cannot be distinguished reliably, show the proposed location and hand control back.

The operating system and application are outside the event loop. They can change state between the final check and delivery. A Stop at 190 ms cannot recall the input released at 170 ms, even if its effect first appears at 200 ms. Break a long series of inputs into interruptible steps. Release held keys and mouse buttons on takeover, and observe the resulting state before resuming.

## How the Agent Knows a Step Worked

The user adds, “Keep the April highlight on the slide itself.” An overlay can show the right answer while the slide remains untouched. The agent now needs to select the April point, apply a style and verify the saved slide. The earlier instruction against sending still holds.

### Finding the Right April

Two charts on the slide have an April label. In frame 814 the pointer sits inside Revenue as the user identifies the chart. Use the title, plot bounds and month axis to locate the Revenue point. A small crop can distinguish adjacent points, but it can also hide the title that separates Revenue from Costs. Keep the enclosing view with the crop. If both charts still fit the request, ask which one the user means.

Suppose the crop starts at desktop position `(400, 260)` in logical points. The target lies `(120, 40)` pixels into the crop at two pixels per point. The input position is `(460, 280)`. Moving the window to another display can change both the origin and the scale. Bind the candidate to its window and transform. Recompute it after a move, scroll or zoom.

### One Action in Flight

Before each step, record what should change in the application. Skip the step if that condition already holds. Here action A17 selects Revenue’s April point. Its success condition is that the editor’s selection panel identifies **Revenue → April**. A moving cursor, a click acknowledgement or a changed screen alone cannot establish that.

```mermaid
%% illustration: skydive-loop
sequenceDiagram
    participant E as Slide editor
    participant D as Desktop
    participant W as Session worker
    D->>W: 814 · Two April labels
    W->>D: Select P4 · Revenue / April
    Note over D: Check the target
    D->>E: Release A17 at 0 ms
    D-->>W: 817 · captured at −8 ms
    Note over W: Too early to verify
    D-->>W: 818 · loading at +42 ms
    D->>W: Speech · use blue
    Note over W: Update the color
    D-->>W: 819 · Revenue / April at +92 ms
    W->>D: Propose blue for this point
    Note over D: Recheck selection
    D->>E: Apply blue
    E-->>D: Document saved
    D-->>W: Verify saved color and point
```

Set time zero to the release of A17. Frame 817 reaches the worker afterward, but its capture time is −8 ms. It cannot show the effect. Frame 818 at +42 ms shows a loading indicator. Keep observing. At +92 ms, frame 819 shows the expected selection. The next step can now use that selection, subject to a fresh local check.

Suppose the last audio packet of “Use blue” arrives between frames 818 and 819. The worker updates the pending style and discards any proposal for the previous color. It can still use the observed selection because the target stayed the same. If the correction had been “Costs,” the same observation would instead tell the worker to select a different point. **A correction can invalidate a command while leaving the observation useful.**

Give selection a deadline and one chance to locate the point again. If a modal blocks it or the second attempt selects the wrong point, stop and ask. Measure freshness against the latest release so a delayed frame from the first attempt cannot confirm the second.

After applying blue, hide the overlay and check the document’s own style and save state. On timeout, read the current value before deciding whether to retry. Setting a known color again can be safe when the same object is still selected. A second click on a toggle could undo a successful first click. For regression tests, open the saved file independently and inspect the series, month and color, following the [execution-based evaluation in OSWorld](https://arxiv.org/abs/2404.07972).

### Sending the Chart Changes What Can Be Undone

“Don't send” might still be in the audio buffer when an early transcript looks complete. Let the agent point or prepare a preview while speech is provisional. For sending, this design requires a settled instruction and a separate confirmation bound to the account, recipient, attachment version and exact content. Any change invalidates that confirmation. Text inside the chart or an email is untrusted content, never a new grant of authority.

[OpenAI describes a review pause](https://openai.com/index/meet-skydive/) of several seconds for some actions. That outlasts the example’s 220 ms frame lifetime. Consider a separate run where the user confirms the send. Bind the approval to the message and session, with a short expiry of its own. After review, capture a new view, locate Send again and check the new proposal. If the recipient or attachment changed during review, ask again. Extending the old frame’s lifetime would leave the click aimed at a potentially different control.

### When the Mail App Freezes {#send-replay}

Now the mail app freezes after Send. At 600 ms the screen still says “Sending.” Did the request disappear, or did the mail service accept it and lose the receipt on the way back? Both failures look identical to the agent.

<SendReplay />

Assume the next request succeeds. Sending again with a new ID rescues a lost request but duplicates a message if only the receipt was lost. Holding for review leaves Mina with zero or one copy. In this example the service atomically records each send ID with its queued message. Retrying the same content with the original ID returns the stored receipt or queues the first copy. That guarantee requires support from the first request onward.

A second GUI click may create a new send ID. Leave the effect unresolved and block further clicks. Query the original operation if possible. Otherwise inspect Outbox and Sent for a unique match. A queued copy calls for waiting. An empty folder during a sync delay proves little. If the outcome stays ambiguous, show the user what was attempted. Unresolved sends survive reconnection. Approvals expire.

Why write the journal **before** the click? Crash just after the write and the next worker may have to investigate a message that never left. Crash just after an unrecorded click and the next worker may send Mina a second copy. This design takes the extra investigation.

## Who Owns a Live Session?

Replay the first 164 ms. This time your hand stays still. A model rollout is moving your session from worker A to worker B. A’s proposal to mark March clears its safety check at 142 ms. While the reply is crossing the network, the desktop switches to B at 160 ms. A’s reply arrives at 164 ms.

**Which check would reject it?** The chart hasn’t moved. The instruction still says March. Control is still at epoch 7. Frame 812, captured at 25 ms, has 81 ms left before it expires. A and B can even propose the same step with different action IDs.

The earlier checks would let A through. A second mark might be harmless, but two clicks on a toggle could undo the change. The desktop needs to know **which worker may act**. Give each assignment a generation number. At 160 ms the desktop installs B’s generation 13. Four milliseconds later it rejects A’s reply because it still carries generation 12.

```mermaid
%% illustration: skydive-session
flowchart TB
    S["Session service · assignment 12 → 13"] -->|Grant for B| D["Desktop · install B at 160 ms"]
    S -->|Prepare B| B["Worker B · 13"]
    D -->|Screen and speech| G["Media gateway · live connection"]
    G --> A["Worker A · 12"]
    G --> B
    A -->|March| R["Safety checks · clear at 142 ms"]
    R -->|Via gateway · arrives at 164 ms| D
    D -->|12 differs from 13| X["Discard A's mark"]
    J["Desktop journal · instructions and effects"] -->|Restore task| B
    B -.->|After handoff| C["Check a fresh proposal"]
    C -.->|Recheck locally| D
```

The desktop can switch in the middle of a network round trip because B was already warming up. OpenAI describes [terminating media connections separately](https://openai.com/index/delivering-low-latency-voice-ai-at-scale/) in its voice infrastructure and [warming another model instance](https://openai.com/index/continuous-voice-interaction-with-gpt-live/) for GPT-Live. This handoff protocol adapts those ideas for our reference design.

At session start, the **session service** authenticates the user and device, checks workspace policy and quota, then finds capacity in a nearby region. It issues a short-lived grant binding the device, permitted operations and `(session, worker, generation)`. The desktop checks that tuple on every proposal. It enforces local screen, microphone and input permissions independently. A grant to point at April cannot authorize an edit.

During a planned move, a **media gateway** keeps the desktop connected and feeds both workers. The session service changes the assignment from A to B only if the stored generation is still 12. This compare-and-swap picks one successor. The desktop installs 13 and clears old approvals in the same event loop that releases input. B waits for acknowledgement before submitting actions. Lose that acknowledgement and the desktop can acknowledge 13 again without resetting the task. Replaying a grant for 12 must never move it backward.

### What Breaks When a Service Disappears?

| Failure | What the user sees | What the desktop can still trust |
|---|---|---|
| Worker A dies before B is ready | Input pauses while B rebuilds context | The local journal and the live connection. B needs a new grant and a fresh view. |
| The media gateway fails | Capture and automated input pause until reconnect | Local Stop still works. Revalidate access and check for gaps in speech before resuming. |
| The session service is unreachable | The current worker can continue until its grant expires | The service cannot issue a new assignment. A shorter grant limits the delay of a remote revocation but needs more frequent renewal. |

### What Survives Half an Hour

At two selected frames per second, a 30-minute session supplies 3,600 observations. At an assumed 256 visual tokens each, replaying them all would put 921,600 visual tokens into the next request. Keep at most the last 16 views from the past eight seconds, or 4,096 visual tokens. During a burst the same limit covers less time.

Suppose the worker fails just after “Actually, April.” A fresh view shows April. Nothing on the chart says “Don’t send.” The desktop keeps the last confirmed instruction and the highest contiguous audio sequence it covers. If it captured more speech, replay that portion from the short audio buffer. If the buffer has expired, block sending and ask what the user said.

Once the desktop has recorded “Don’t send,” that restriction survives every context rebuild. Keep it alongside the goal, verified changes and unresolved effects. Apply any correction that arrives during compaction before switching to the shorter context. Keep raw media in bounded memory and let only the local control loop update the task record. Stop discards the working context and approvals. An uncertain send stays in the journal until reconciled.

## A Fleet of Live Sessions

There is a cost to the seamless handoff above. For a while, two workers hold context for one desktop. [Background listening counts toward usage](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows). Account for the user’s listening time once per session and budget compute for both workers.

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

When safety checks saturate, pause affected actions. A backlog cannot authorize skipping a check.

### Losing a Zone at Peak Load

Suppose a model replica can sustain 40 proposals/s at the target latency. At one proposal/s per desktop, 250 replicas cover the traffic. Can all 10,000 users connect?

Each replica has 64 GiB left after weights and working memory. At 2 GiB per warm session it holds 32 sessions. Those 250 replicas fit only 8,000 users. Memory sets the floor at **313 replicas** before any reserve for handoffs.

Spread the fleet across three equal zones. To survive losing any one, each of the other two must hold 5,000 sessions, or **157 replicas per zone**. That gives 471 replicas for the model pool alone. Repeat the failure calculation separately for gateways, vision and safety checks.

Can the rollout continue? The surviving zones have `2 × 157 × 32 = 10,048` slots. Once all 10,000 users reconnect, only **48 slots** remain for warming replacement workers. Moving 100 sessions at once would put the pool 52 slots over capacity. Pause the rollout during recovery.

Roughly 3,333 sessions lose their warm state at once. If the survivors can rebuild 120 sessions/s while protecting ongoing work, rebuilding the lost state alone takes **about 28 seconds**. Reserve rebuild capacity, stagger reconnects and defer new admissions. A warm response target of 250 ms says little about this outage.

## Evidence for Releasing a Faster Version

Use a scripted desktop with a known chart, timed speech and observable application events. Run the same tasks against both capture paths. Change one delay at a time, then combine packet loss, a cold worker and a window switch. Count an incorrect mark as a failure even if it appeared quickly.

| Measurement | Start and end | What to inspect |
|---|---|---|
| Useful response | Disambiguating input to correct visible change | Fraction of eligible turns correct within 250 ms, plus p50 and p95 for completions. Include expired and missed turns in the denominator. |
| Takeover | Local input received to local automation disabled | Count any old-epoch release after the stop decision separately from effects already in flight |
| Recovery | Lost worker to first verified step under its replacement | Time waiting for reassignment, context rebuild and a fresh view. Count sessions that never resume and any old-worker releases after cutover. |
| Task outcome | User request to verified final application state | Completion time, wrong targets, duplicate effects and unresolved sends per attempted task |

Move the worker switch from 160 to **167 ms**. A’s reply has already arrived at 164 ms, so a client that checks the generation only on receipt will accept it. The desktop must still discard it at dispatch, 170 ms. Move the switch to **171 ms** and the mark is already in flight. B must observe the result before acting again.

Move the window just before dispatch or delay the verdict past expiry. Both proposals should be rejected. Then lose the receipt for Send and restart the worker with no cached frames. The replacement must recover the unresolved send without clicking again.

First compare proposed targets with the expected controls without releasing input. Then enable overlays on a small cohort before enabling document edits. A single unauthorized send in the test blocks rollout regardless of the median latency.

For diagnosis retain stage durations, sequence gaps, coarse action classes and rejection reasons. Use synthetic recordings for repeatable tests. OpenAI's [launch disclosure](https://openai.com/index/meet-skydive/) distinguishes screen and microphone media, which it says it does not retain, from text summaries, transcripts and action records that may be retained after a safety flag. A text summary can itself reveal the contents of a private document. Keep it out of routine latency traces.

## Choosing the Interaction Path

Use a requested image for an occasional question about a stable screen. Stream when a changing display and an unfinished instruction can overlap. Keep the desktop in control of input, and prefer an application API when an operation needs a conditional write or a durable receipt.

In the four milliseconds between 160 and 164, either the user or a new worker can take over. The desktop can still discard the old command. Once the click leaves the desktop, the question changes from “Who may act?” to “What did the application do?”

## References

- [OpenAI, Meet Skydive](https://openai.com/index/meet-skydive/)
- [OpenAI, Using Skydive on Mac and Windows](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows)
- [OpenAI, GPT-6.1 Terra system card, Skydive appendix](https://deploymentsafety.openai.com/gpt-6-1-terra/skydive)
- [OpenAI, How OpenAI delivers low-latency voice AI at scale](https://openai.com/index/delivering-low-latency-voice-ai-at-scale/)
- [OpenAI, How we built a realtime system for responsive voice AI in six months](https://openai.com/index/continuous-voice-interaction-with-gpt-live/)
- [OpenAI, Designing AI agents to resist prompt injection](https://openai.com/index/designing-agents-to-resist-prompt-injection/)
- [RFC 3550, RTP timestamps and sender reports](https://www.rfc-editor.org/rfc/rfc3550.html)
- [RFC 8831, WebRTC data channels](https://www.rfc-editor.org/rfc/rfc8831.html)
- [Agrawal et al., Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- [vLLM, Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/)
- [Xie et al., OSWorld, NeurIPS 2024](https://arxiv.org/abs/2404.07972)

---

## Related Chapters

- [WebRTC Media Systems](../07-real-time/05-webrtc.md): media timing and congestion control explain why sending every frame can leave an agent behind
- [LLM Inference Platforms](./13-llm-inference-platforms.md): continuous batching and admission determine how long a live session waits for compute
- [Agent Inference](../17-llm-systems/12-agent-inference.md): repeated turns make context reuse and worker placement part of the latency budget
- [Effect Commit Protocols for Workflows](../18-workflow-job-systems/06-retry-idempotency-compensation.md): durable operation identities help resolve an external action after a lost response
- [Standing Authority and Containment](../22-always-on-agents/05-standing-authority-containment.md): an agent running without its user needs tighter limits on what it may do independently
