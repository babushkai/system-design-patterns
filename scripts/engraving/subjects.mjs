// Match the component name, not verbs in subsequent lines. Specific subjects
// precede broader ones, e.g. a shard router is a switch, not a disk.
const roles = [
  ['breaker', /circuit breaker|breaker state|kill switch|circuit.?break|遮断|サーキット/],
  ['phone', /mobile|phone|ios\b|android|モバイル|スマホ/],
  ['browser', /browser|\bweb\b|front.?end|website|ブラウザ|フロント/],
  ['terminal', /client|caller|laptop|desktop|device|contender|端末|クライアント/],
  ['user', /^(users?|customers?|human|admin|operator|developer|person|reviewer|general|lieutenant|judge|challenger|proposer|alice|bob|participants?|principal|buyers?|holder|owner)\b|ユーザ|利用者|管理者|開発者/],
  ['switch', /\blb\b|\bl[47]\b|vtgate|balance|load balanc|connector|\bsfu\b|\bice\b|bridge|router|switch|fan.?out|partitioner|ingress|egress|multiplex|routing|dispatch|shuffl|ルータ|分散器|ルーティング|ロードバランサ/],
  ['gateway', /gateway|proxy|sidecar|envoy|nginx|ゲートウェイ|プロキシ|サイドカー/],
  ['site', /failure domain|data ?cent(er|re)|\bcell\b|availability zone|^zone |データセンター|障害ドメイン/],
  ['network', /\bedge\b|cdn|traffic|\bpop\b|sydney|tokyo|paris|nyc|ams-ix|de-cix|cloudfront|cloudflare|akamai|resolver|region|internet|network|dns|anycast|subnet|\bvpc\b|zone|リージョン|ゾーン|ネットワーク|トラフィック/],
  ['cache', /^l[123]\b|cache|redis|memcached|buffer|memory|memtable|ram\b|キャッシュ|メモリ|バッファ/],
  ['queue', /queue|broker|kafka|topic|inbox|outbox|pub.?sub|キュー|ブローカー|トピック/],
  ['lock', /encrypt|decrypt|cipher|kms|secret|credential|private key|password|\block\b|mutex|lease|protected resource|暗号|秘密|認証情報|ロック/],
  ['shield', /security|auth(?!or)|trust|firewall|identity|permission|session|token|policy|certificate|oauth|\biam\b|\btls\b|access control|権限|認証|認可|ポリシー|証明書|ガードレール/],
  ['money', /payment|wallet|refund|billing|charge|bank |カード|決済|支払/],
  ['signal', /connection|bandwidth|signal|rtc|radio|communication|presence|^online$|接続|配信/],
  ['envelopeStack', /email|sms|notifications?|tweets?|push |メール|通知/],
  ['view', /image|video|encoding|encode\b|4k|media|av1|dolby|動画|映像|画像/],
  ['tape', /archives?|backup|retention|cold storage|tape|アーカイブ|バックアップ/],
  ['journal', /\blogs?\b|ledger|journal|event stream|history|audit|\bwal\b|manifest|ログ|履歴|台帳/],
  ['index', /\bindex(es|er)?\b|catalog|metadata|fragment|directory|table\b|カタログ|索引|ディレクトリ/],
  ['chip', /tp rank|cpu|gpu|tpu|hardware|accelerator|cuda|tensor/],
  ['model', /layernorm|encoder|feed-forward|train|embed|prompt|generation|synthesis|deep learning|sonnet|opus|\bmodel|\bllm|inference|vector|predict|feature|transformer|attention|モデル|学習|予測|特徴|推論|埋め込み|ベクトル/],
  ['stack', /\blevel \d|sst|partition \d|chunk|\bblock\b|layer|data pages|分割|ブロック/],
  ['database', /vttablet|bigtable|etcd|zookeeper|raft|chubby|consul|tablet|blob|database|\b(?:db|sql|s3|gcs|hdfs|kv)\b|mysql|postgres|dynamo|cassandra|storage|store\b|disk|volume|bucket|shard|replica|replication|warehouse|lake|registry|snapshot|永続|データベース|ストア|ストレージ|シャード|レプリカ|ディスク|保存/],
  ['codebook', /config|sequencer|architecture|controller|supervisor|orchestrat|コントローラ|設定/],
  ['sandbox', /sandbox|environment|container|shipment|環境|コンテナ/],
  ['flag', /\bgoal\b|\bdone\b|milestone|finish|objective|\btarget\b|\b200 ok|ship \/ no ship|目標|終了/],
  ['code', /\bcode\b|compile|parser|parse,|bash|script|source revision|review diff|コード|ソース/],
  ['fleet', /cluster|fleet|servers\b|nodes\b|pool\b|backends|workers\b|クラスタ|プール/],
  ['retry', /retry|rollback|replay|restore|recover|resum|backoff|再試行|リトライ|復旧/],
  ['calendar', /schedul|cron|calendar|booking|スケジュール|予約/],
  ['clock', /\b(hours?|minutes?|days?|seconds?|sec|ms)\b|gps|duration|uncertainty|time|clock|delay|deadline|ttl|latency|expir|drift|stratum|wait|^away$|時刻|タイマ|待機|期限|遅延|秒/],
  ['alarm', /down\b|exhaust|abuse|✗|quarantin|blocked|conflict|disaster|bug |fail|risk|error|alert|alarm|reject|crash|fault|bad\b|outage|incident|invalid|deny|denied|^busy$|^offline$|失敗|エラー|障害|警告|アラート|拒否/],
  ['scope', /telemetry|health|drift|instrumentation|trace |健全性|テレメトリ|診断指標/],
  ['monitor', /monitor|metric|trac(?:e|ing)|observ|dashboard|profil|instrument|analytics|監視|計測|メトリクス|トレース|指標/],
  ['balance', /quota|cost|budget|trade.?off|capacity|rate limit|weight|limit|fair|score|ranking|permit|コスト|予算|容量|制限|評価/],
  ['filter', /classifier|select|transform|normalize|group by|filter|dedup|reduc|aggregat|prun|sampl|compress|フィルタ|集約|圧縮|サンプリング/],
  ['search', /query|\bread|search|retriev|lookup|inspect|discover|scan|index|検索|読み|インデックス|取得/],
  ['verify', /verif|valid|review|test|check|approv|allow|success|complete|accept|ack\b|confirm|pass\b|evalua|promotion gate|^ci |\bgate\b|承認|検証|チェック|テスト|確認|成功|完了|審査/],
  ['write', /writ|insert|edit|update|append|mutat|delete|put\b|commit|書き|更新|削除|追加/],
  ['deploy', /deploy|release|artifact|package|build|rollout|デプロイ|ビルド|リリース/],
  ['tools', /repair|reconcil|fix |tool|harness|shell|command|ツール|実行環境/],
  ['worker', /worker|consumer|producer|executor|runner|agent|process|ワーカ|エージェント|コンシューマ|プロデューサ/],
  ['pipeline', /distribution|collector|shipper|pipeline|stream|batch|workflow|stage|ingest|transport|delivery|パイプライン|ストリーム|ワークフロー/],
  ['mail', /message|request|response|event|webhook|publish|send|subscriber|payload|通信|メッセージ|応答|イベント/],
  ['rack', /\bapp\b|server|service|serving|dependency|hosting|backend|host|node|leader|follower|application|api|origin|coordinator|authority|master|primary|peer|instance|endpoint|machine|system|サーバ|サービス|ノード|システム|アプリ|リーダ|フォロワ|^[a-z]\d?$/],
  ['fork', /scaling|alternate|strategy|approach|consistent hash|mapping|^cp |decompos|causal|branch|split|merge|decision|route|choice|version|plan|path|選択|分岐|マージ/],
  ['gear', /assignment|allocation|apply|sequence|task|job|control|manage|operat|running|execute|loop|step|action|compute|engine|runtime|タスク|ジョブ|処理|実行|制御/],
]

export function subject(label, kind) {
  const name = label.toLowerCase().trim()
  if (kind === 'state') {
    if (/allow calls|calls pass|requests pass|allow all|^online$|^active$|^available$/.test(name)) return 'passed'
    if (/probe|test call|limited request/.test(name)) return 'breaker'
    if (/failed|reject|abort|error|denied|quarantin|invalid|gap|失敗|拒否/.test(name)) return 'failed'
    if (/retired|stopped|closed|cancel|disabled|blocked|terminat|isolated|expired|deleted|suspended|offline|dnd|ended|停止/.test(name)) return 'stopped'
    if (/ready|passed|healthy|success|complet|accepted|committed|stable|succeeded|acknowledged|done|sold|完了/.test(name)) return 'passed'
    if (/pending|waiting|planned|queued|idle|new|created|held|away|待機/.test(name)) return 'waiting'
    if (/retry|backoff|recover|rollback|rolledback|reset/.test(name)) return 'retry'
    return 'running'
  }
  if (kind === 'decision' || /[?？]$/.test(name)) return 'decision'
  return roles.find(([, pattern]) => pattern.test(name))?.[0]
    ?? (kind === 'cylinder' ? 'database' : kind === 'participant' ? 'rack' : 'sheet')
}
