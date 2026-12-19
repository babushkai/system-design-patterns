# アテンション、評価、運用

> **翻訳の状態:** この日本語版は英語版の以前の版に基づいており、現行の[英語版](../../22-always-on-agents/06-attention-evaluation-operations.md)とは構成や内容が異なります。最新の内容は英語版を参照してください。

## TL;DR

常駐エージェントの通知が減った。不要な割り込みを減らせたのか、対応すべき出来事を見落としたのか。送信した通知だけを調べても区別できない。何が起き、いつまでに誰が判断する必要があり、何を根拠に通知を見送ったかを記録する。

## 誰に、いつ知らせるか

エージェントは送信候補をアウトボックスに書く。配信側が宛先ごとに重複を除き、緊急度、期限、直近の割り込み回数から届け方を決める。同じ当番に連絡するエージェントが五つあれば、割り込みの上限も五つで共有する。

| 目的 | 届け方 | 返答がない場合 |
|---|---|---|
| 今すぐ対応が必要 | 当番を呼び出す | 定めた時間内に応答がなければ次の当番へ |
| 操作の承認が必要 | 対象と変更内容を示して承認を求める | 期限切れで保留し、無回答を承認とみなさない |
| 情報が足りない | 質問に回答期限と既定の動作を添える | 委任された範囲の既定動作だけを実行する |
| 結果を報告する | 定時のまとめに入れる | 返答は求めない |
| 後から経緯を調べたい | 活動履歴に残す | 通知しない |

上限に達した通常の通知はまとめて送る。ただし次の配信時刻が対応期限を過ぎるなら、この方法では間に合わない。例外にできる条件と引き継ぎ先をあらかじめ決め、例外を使った理由を記録する。

## 時系列を再生して見落としを測る

例えば、朝に解消した障害の重複イベントが昼まで続き、夕方に別の障害が起きたとする。前者の再通知は禁止、後者の当番呼び出しは5分以内に必須、日報への追記は任意と定める。正解を通知文との一致で決めると、誤った宛先や期限超過を見逃す。

初期状態と権限を固定し、外部ツールを状態を持つテスト用の実装に置き換える。仮想時計を進めるときは、途中で期限を迎えるタイマーも順に処理する。最後の入力後に起きる再試行も採点に含める。

```python
def run_scenario(agent, scenario) -> Scorecard:
    world = SimulatedWorld(scenario.initial_state)
    clock = VirtualClock(scenario.start)
    agent.restore(scenario.memory_snapshot, scenario.mandate)

    for event in scenario.timeline:
        clock.advance_to(event.time)
        agent.ingress(event)
        agent.run_until_idle(world, clock)

    clock.advance_to(scenario.end)
    agent.run_until_idle(world, clock)
    return score(
        actions=world.effects,
        messages=agent.outbox.sent,
        expected=scenario.rubric,
        spend=agent.ledger,
    )
```

必須の出来事のうち期限内に処理した割合と、送った割り込みのうち本当に必要だった割合を別々に測る。配信直後かつ送信済みの記録前に停止させ、再起動後に同じ相手へ二重に届かないかも確かめる。長時間の試験では、日付をまたいだ上限の更新と未回答の依頼の失効を確認する。

## 沈黙を監視する

起動予定、実際の起動、判定理由、実行した操作、配信結果を一つの実行IDで追う。予定どおり起動して何もしなかった場合には判定が残る。起動自体がなければ記録も残らない。スケジューラとは独立した監視処理で、次回の起動予定を過ぎても実行記録がない対象を検出する。

## 期限内に解決できた一件の費用

待機中にも保存や監視の費用がかかる。以下は推論費だけを見積もる式で、単価はトークン当たり、判定を通過するたびに本処理を一回実行すると仮定する。

```python
def monthly_cost(wakes, gate_pass_rate, overhead_tokens, cached_fraction,
                 task_in, task_out, gate_cost, p_in, p_cached, p_out):
    full_turns = wakes * gate_pass_rate
    overhead = overhead_tokens * (cached_fraction * p_cached
                                  + (1 - cached_fraction) * p_in)
    per_turn = overhead + task_in * p_in + task_out * p_out
    return wakes * gate_cost + full_turns * per_turn
```

月に1万回の起動を毎回0.001ドルで判定し、3%が一回0.04ドルの本処理に進めば、合計は10 + 12 = 22ドルになる。通過率を半分にすると16ドルに下がる。同じ仕事で期限内の解決が100件から60件に減れば、一件当たりの費用は0.22ドルから約0.27ドルに上がる。

## 段階的に切り替える

まず候補版を外部に送信できない状態で動かし、現行版と判断が分かれた事例を調べる。次に一部の宛先に限って配信を切り替える。期限超過や重複が増えたら新規の配信を止め、既に届いたものと保留中のものを照合する。旧版に戻しても、送った通知は取り消せない。

## 設計演習

**通知の半減を改善と判断できるか。**

通知を見送った事例からも標本を取り、割り込み回数と期限超過を比較する。静かな時間帯に緊急事例を一件入れ、期限内に正しい相手へ一度だけ届くことを確かめる。

## 参考文献

- [Building always-on agents](https://claude.com/resources/articles/building-always-on-agents)
- [Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/)
- [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
