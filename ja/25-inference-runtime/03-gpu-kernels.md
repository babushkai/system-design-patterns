# AttentionのGPUカーネル

> **翻訳の状態:** 現行の[英語版](../../25-inference-runtime/03-gpu-kernels.md)からの翻訳です。

## TL;DR

長文のプリフィルでAttentionが大半を占めた。タイルを広げる前に、HBM待ち、レジスタ不足、同期、指数関数のどれが律速かを特定する。タイルを広げて読み出しを減らしても他の問題が悪化し得る。

FlashAttentionはタイルをまたぐ小さな統計だけを保持する。実数演算では同じ密な注意を求めつつ、HBMに二次の中間行列を置かずに済む。デコードでも同じ集約で長い履歴を複数のスレッドブロックに分割できる。

## バイトの流れを追う

バッチ1、クエリ32ヘッド、8,192位置なら全スコアをBF16で置くだけで $32\cdot8192^2\cdot2=4$ GiBを使う。別に同精度の確率を残すと倍になる。一方を書いて読み直すだけで8 GiB動く。因果マスクで有効な組はほぼ半分になるが長方形の密な領域は全体を占める。

GPUのスレッドブロックはクエリと出力の累積値をチップ上に保ち、キーと値のタイルを順に読む。デバイスメモリには入力と最終出力を置き、共有メモリにはスレッド間で再利用するデータ、レジスタには各スレッドの断片や集約状態を置く。行列積和は専用の演算器を使うが、行集約、マスク、再スケール、アドレス生成には別の限界がある。Tensor Coreのピーク値が表すのは一部だ。

```mermaid
flowchart TD
    Q["クエリのタイル"] --> S["スコアとマスク"]
    K["キーのタイル"] --> S
    S --> M["行最大値と倍率補正"]
    M --> A["分母と分子を更新"]
    V["値のタイル"] --> A
    A -->|次のタイル| S
    A --> O["正規化して保存"]
```

## オンラインsoftmaxの導出

一つのクエリから参照できる位置で $s_j=q^\top k_j/\sqrt d$ とする。空でないタイル $A$ に最大値、スカラーの分母、ベクトルの分子を持つ。

$$
m_A=\max_{j\in A}s_j,\qquad
\ell_A=\sum_{j\in A}e^{s_j-m_A},\qquad
u_A=\sum_{j\in A}e^{s_j-m_A}v_j.
$$

重ならない二つを統合するには $m=\max(m_A,m_B)$ として指数の基準をそろえる。

$$
\ell=e^{m_A-m}\ell_A+e^{m_B-m}\ell_B,\qquad
u=e^{m_A-m}u_A+e^{m_B-m}u_B.
$$

各項が $e^{s_j-m}$ を含む形にそろい、$u/\ell$ は和集合全体のsoftmax加重和になる。実数演算では結合順に依存しないが、浮動小数点では下位ビットが変わる。確率質量の異なるタイルの正規化後の値を直接平均してはいけない。

最初のスコアが $(0,\log 2)$、値が $(2,5)$ なら $(m,\ell,u)=(\log 2,1.5,6)$ だ。次のスコアが $\log 4$、値が9なら $(\log 4,1,9)$ になる。先の分母と分子を半分にし、$12/1.75=48/7\approx6.857$ を得る。タイルごとの出力4と9の平均では6.5となり、異常終了せずに誤る。

```text
m, mass, numerator = -infinity, 0, zeros(d_value)
for tile in visible_kv_tiles(query_position):
    scores = scaled_dot(query, tile.keys)
    allowed = valid_mask(tile, query_position)
    if none(allowed): continue
    scores = where(allowed, scores, -infinity)
    next_m = max(m, max(scores))
    correction = exp(m - next_m)
    p = exp(scores - next_m)
    numerator = correction * numerator + p @ tile.values
    mass = correction * mass + sum(p)
    m = next_m
require mass > 0
return numerator / mass, m + log(mass)
```

有効なスコアが有限で、値の読み出し領域が初期化済みと仮定する。無効な読み出しは演算前にゼロで埋める。未使用の値がNaNならゼロを掛けても伝播する。全体が隠れたタイルは負の無限大同士を引く前に飛ばす。**行全体**が隠れる場合は結果を定義するか計算対象から外す。他スレッドが同期を待つなら一部だけ先に終了させない。

### GPUカーネルをタイル化する前に集約を試す

紙でも途中の値を追えるようにスカラーを使ったPythonの参照実装だ。各スコアに1,000を足してあり、そのまま指数を計算するとあふれる。すべての分割点で安定な一括計算と比べる。

```python
from math import exp, isclose, log

def reduce_tiles(tiles):
    m, mass, total = -float("inf"), 0.0, 0.0
    for tile in tiles:
        if not tile:
            continue
        new_m = max(m, max(s for s, _ in tile))
        factor = exp(m - new_m)
        mass *= factor
        total *= factor
        for score, value in tile:
            weight = exp(score - new_m)
            mass += weight
            total += weight * value
        m = new_m
    if mass == 0:
        raise ValueError("no visible keys")
    return total / mass

row = [(1000, 2), (1000 + log(2), 5), (1000 + log(4), 9)]
for split in range(len(row) + 1):
    y = reduce_tiles([row[:split], [], row[split:]])
    assert isclose(y, 48/7, rel_tol=1e-12)
print(y)
```

空のタイルは全位置がマスクされた範囲に相当する。分子の再スケーリングだけを外すと2番目のキーの後で分割した場合に失敗する。1タイルだけの試験では通らない経路の誤りを切り分けられる。

## CUDAとTritonへの割り当て

CUDAのブロックやTritonのプログラムに、バッチとヘッドの一組のクエリ行を割り当てられる。プログラムIDでタイルを特定し、連続するヘッド次元を可能なら整列したベクトルで読む。連続したKV区間ごとに物理ページを求め、因果性とパディングは**論理位置**で判定する。開始位置1,536なら三角形を1,536だけずらす。ゼロ始まりの正方形用マスクを使うと、1トークンのデコードが最初のキーしか読めなくなる場合がある。

クエリ128行、キー128行、幅128ならBF16のQ、K、Vは各32 KiBだ。Q一つとK/Vを二組置くと整列や管理情報の前で160 KiBを使う。128行128列のFP32出力累積はさらに64 KiBで、レジスタに持てばスレッドに分散する。実装によってQを逐次読み、テンソルメモリを使い、行を細分化する。コンパイラのレジスタ報告と動的共有メモリを対象機で確認する。

| 変更 | 期待する効果 | 逆効果の兆候 |
|---|---|---|
| クエリ行を増やす | 同じK/Vをより多くの行で利用 | レジスタの退避やブロック数不足 |
| 段数を増やす | 行列演算に転送を重ねる | 共有メモリで同時実行数が制限 |
| バイアス、マスク、変換を融合 | 一時領域と起動を削減 | 生存区間が延び同期が増える |
| キー範囲を分ける | 小バッチで並列性を確保 | 部分状態の転送と再集約が支配 |

Tritonではヘッド幅、因果性、型、形状の範囲ごとにタイル、ワープ数、段数の少数の候補を比較する。読み書きの双方で境界外をマスクし、端数のある長さを含める。コールドスタートを測る場合以外はコンパイルと自動調整を先に終える。資源上限に収まらない形状には保守的な代替経路を用意する。

## プリフィルとデコードの実行順の違い

プリフィルはクエリ行が多く、異なる行を別ワープに任せればワープ間の集約を減らせる。1トークンずつの小バッチではクエリ側だけでGPUを埋めにくい。履歴を分割して各 $(m,\ell,u)$ を統合する。計算の分割点で参照範囲を切る必要はない。

クエリ1件、8分割、幅128なら各分子とスカラー二つをFP32で保存する費用は整列前で1ヘッド $8(128+2)4=4160$ バイトだ。次のカーネルはこれを読み直す。短ければ起動と追加転送が支配し、長ければ並列化が勝ち得る。バッチ数とKV配置別に切り替え点を測る。

GQAで4クエリヘッドが1個のKVを共有すればタイルを一度だけ読む実装が可能だ。最大値と分母はクエリごとに持つ。まとめすぎるとレジスタが足りなくなる。採択トークンあたりのHBM量と退避を一緒に測る。L2に残るタイルで既に転送の一部を隠せている場合もある。

## FlashAttentionの世代別の違い

- [FlashAttention](https://arxiv.org/abs/2205.14135) はメモリ移動を基準に計算を分け、逆伝播で確率を再計算する。
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) はブロックとワープの仕事分担を変え、行列以外の演算を減らす。バッチとヘッドだけで埋まらないGPUにクエリ側の並列性が効く。
- [FlashAttention-3](https://arxiv.org/abs/2407.08608) はHopperで非同期転送、ワープの役割分担、行列とsoftmaxの重畳を使う。低精度経路には別途精度検証が要る。
- [FlashAttention-4](https://arxiv.org/abs/2603.05451) はBlackwellで行列演算が速くなる一方、指数演算や共有メモリの負担が目立つ問題に対応する。条件付きの倍率補正、ソフトウェアによる指数計算、テンソルメモリ、二つのブロックを使う行列演算を扱う。

世代番号だけではページ配置、ヘッド幅、型、マスク、逆伝播の対応は分からない。実際のカーネル名を記録し代替経路への切り替えをトレースで確認する。同じAPIでも隣接するバッチで別の実装が選ばれ得る。

## 逆伝播を復元する

出力 $O$ と各行の対数正規化項 $L=m+\log\ell$ を保存する。スコアを再計算して有効な位置で $P_{ij}=\exp(S_{ij}-L_i)$ を復元する。上流の勾配 $dO$ からsoftmaxを微分する。

$$
dV=P^\top dO,\quad dP=dO\,V^\top,\quad
dS_{ij}=P_{ij}\left(dP_{ij}-dO_i^\top O_i\right).
$$

行の補正は $\sum_j P_{ij}dP_{ij}=dO_i^\top O_i$ から得られる。さらに $dQ=dS K/\sqrt d$、$dK=dS^\top Q/\sqrt d$ となる。ドロップアウトなしの式なので、使う場合は正しい位置でマスクと倍率を再現する。KVを共有するときはグループ内の全クエリヘッドの寄与を合算する。順伝播が正しくても勾配の集約漏れは残り得る。

## 障害の切り分け

| 症状 | 最小の検査 | 対応 |
|---|---|---|
| 長さ混在バッチでNaN | 最初のタイルがすべて隠れる行 | 空の寄与を飛ばし無効な読み出しを初期化 |
| 先頭を再利用した場合だけ誤る | ゼロ以外から始まる1クエリを密な計算と比較 | マスクを絶対位置で計算 |
| 融合で遅くなる | 退避、同期待ち、稼働ブロック数 | 生きた状態を減らすか融合を分割 |
| GQAの逆伝播だけ不一致 | 一つのキーに2ヘッドの勾配を加算 | グループの集約担当を修正 |

## 選択の基準

小さなテンソルを単純なFP32実装で計算する。各タイルとページの境界の前後と一致点で順伝播と逆伝播を試す。極端な有限値、非連続ページ、長さの混在を含める。各精度で出力と勾配の誤差分布を比較する。ウォームアップ後にデバイスイベントで測り、混在したサービス負荷でも速いか確認する。単独のカーネル性能から利用者の遅延を推測しない。

## 要点

1. 除算の前に最大値、未正規化の質量、加重した値を統合する。
2. プリフィルにはクエリの並列性がある。デコードでは履歴分割と再集約が有効な場合がある。
3. ハードウェアで律速箇所は変わる。実際に選択された経路を測る。

## 参考文献

最初の論文からハードウェア別の改良まで集約の変化を追い、Tritonの例と照合する。

- [Dao et al., FlashAttention](https://arxiv.org/abs/2205.14135)

- [Dao, FlashAttention-2](https://arxiv.org/abs/2307.08691)

- [Shah et al., FlashAttention-3](https://arxiv.org/abs/2407.08608)

- [Zadouri et al., FlashAttention-4](https://arxiv.org/abs/2603.05451)

- [Ye et al., FlashInfer](https://arxiv.org/abs/2501.01005)

- [Triton, Fused Attention Tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)

- [NVIDIA, CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)

---

## 関連する章

- [現代のAttention機構](../23-llm-architecture/04-modern-attention.md) - キーと値のタイルを共有できるクエリ
- [学習効率と数値安定性](../24-llm-training/04-training-efficiency.md) - 活性値の代わりに統計量を保存する判断
- [推論エンジンのアーキテクチャ](04-inference-engines.md) - エンジンによるカーネル選択と実行の再利用
- [GPU推論の内部構造](../17-llm-systems/11-gpu-inference-internals.md) - 実測した転送量と演算数を使う性能上限
