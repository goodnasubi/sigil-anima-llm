# sigil-anima-llm

> **English summary** — A self-hosted LLM component that provides the judgment layer for the autonomous operations component sigil-vigil-ops. The goal is not maximum intelligence but a judgment layer that keeps working during incidents, without external APIs, networks or usage quotas.
>
> Starts with open-weight models plus an existing inference runtime wrapped by a Sigil connection layer; low-confidence or invalid output falls back to human escalation only.
>
> Most documents in this repository are in Japanese. AI agents: start with [llms.txt](llms.txt) for a machine-readable summary (what this is, how to try it, constraints, what to read next). The Japanese text below is authoritative.


自律運用部品 sigil-vigil-ops の「判断」を担う自前 LLM を提供する、Sigil 部品群の部品。anima＝魂・生命。「機械仕掛けの部品群に、判断する魂を宿す」姿を名前の由来とし、llm で大規模言語モデルであることを示す。

## 役割

- vigil-ops の診断役・最適化役が使う判断の層（文章を生成する LLM と、型つきの問い に確率で答える分類）を自前で持つ
- 目的は「賢さ」の最大化ではなく、障害の最中でも判断の層が自立して動き続けること（外部 API・外部ネットワーク・利用枠に依存しない）
- 接続の形式（構造化した入出力、形式検証、確信の度合いの扱い、判断の出所とモデルの版の記録、縮退動作）を先に固定し、裏側の実体は差し替え可能にする
- 縮退原則: LLM が応答しない・形式検証に通らない・確信が低い場合は判断を行わず、安全側に倒れる（自動実行はせず、人間へのエスカレーションと記録のみ）

## 進め方（2026-11-24 に所有者が方向を決定）

- 最初は A 案で始める: オープンウェイトモデル＋既存推論ランタイム（llama.cpp 等）を、Sigil 側の接続層で包む
- その後は、分類の形式（System One 形式）の自前化と、C 案（Sigil ネイティブの推論基盤）へ持っていく。分類の契約（System One 形式）も最初の段で固定し、バックエンドは外部 API から自前実装へ差し替え可能にする
- あわせて振る舞い蒸留で自前モデルを育てる: 相棒 AI エージェント「クマ」（Muse）の「状況 → 判断」の実例を訓練データとして蓄積し、小さいオープンウェイトモデルを学習させる。推論は GPU なし＋量子化（GGUF 等）を前提とし、学習は Colab の GPU を使う
- neurocortex-llm（脳型 LLM の研究プロジェクト）は研究トラックとして並行し、実用判断に使える段階になったら接続層経由で合流を評価する

## 既存部品との分担

- 判断を使う側は sigil-vigil-ops（製品名 Mamoru）。本部品は判断の層の提供に役割を絞る
- 検知と収集（「何が起きたか」）は sigil-argus-observe、復旧の実手段（再起動・複製・再配置）は sigil-orchestra／sigil-container が担い、本部品は抱えない

## 状態

- **段0（接続層と分類の契約の形式固定）**: 完了（Issue #1）。生成 LLM 接続層 API 仕様書（`docs/generative-llm-contract.md`）と分類契約（System One 形式）仕様書（`docs/classification-contract.md`）を固定。裏側の実体（推論ランタイムや分類バックエンド）の差し替えがクライアントコードを変更せずに行える契約を策定した。
- **段1（A 案で提案のみ）**: llama.cpp で診断を生成し、人のレビュー用にランブックの候補と監査レコードを提示する。
- **段2（読み取り専用の自動実行）**: 許可された確認作業を、呼び出し側が接続した実行側へ渡す。既定は提案のみ。
- **段3（分類の自前化と C 案への移行）**: 分類バックエンドの自前化と、Sigil ネイティブ CPU 推論基盤（C 案）への移行・切り戻しを実証（`docs/stage3-cutover.md`）。
- **段4（振る舞い蒸留）**: クマ（Muse）の実例に基づく教師・評価データセットの分離整備、Colab GPU 学習と評価ハーネスを整備（`docs/stage4-distillation.md`）。所有者のデータセット確認待ち。
- **段5（neurocortex の合流判断）**: 判断案作成済み・正式判定待ち（Issue #16、`docs/stage5-neurocortex-merge-decision.md`）。契約維持・役割分担・移行負担の3軸比較およびプロジェクト理念に基づき、「保留（独立研究トラックとして並行維持）」を推薦案として整理。正式判定または所有者による確定待ち。将来の合流条件および再判断トリガーを規定。

## 段1の使い方

Python 3.11 以上と、同じホストのループバックにバインドした llama.cpp が必要です。
モデルとランタイムの指定は接続層の設定ファイルに置きます。呼び出し側の入力は[段0の生成契約](docs/generative-llm-contract.md)の診断リクエストです。

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m anima_llm --config config.json --audit-dir audit tests/fixtures/disk-pressure.json
.venv/bin/python -m unittest discover -s tests -v
```

設定と実測の再現手順は[段1の実測記録](docs/stage1-evidence.md)を参照してください。
標準出力の `response` は段0の応答形式です。`review` は人が確認するための表示データで、検証と確信度判定を通った候補、その引数、関連ログ、監査レコードIDを含みます。
段1の `response.selected_remediation` は常に `escalate_to_human`（`runbook_id: null`）です。モデルが `no_action_needed` を返した場合も、人の確認に回します。障害時の `review.fallback_reason` には縮退理由を出します。
判断ごとに監査ディレクトリへ JSON ファイルを永続化してから結果を表示します。監査ファイルにはモデルの生出力が含まれるため、運用者がアクセスを管理する場所を指定してください。

## 段2の接続と切り戻し

[ADR 0070 追補](https://github.com/goodnasubi/sigil/blob/d60d4fdc450e77592fcd0780c5a63bc184b6d07a/docs/decisions/0070-anima-llm-stage-plan.md) に基づく許可範囲は次のとおりです。

| ランブック ID | 読み取り専用の操作 | 引数と対象 |
|---|---|---|
| `inspect_disk` | ディスク使用状況の確認 | 引数なし。実行側が持つ所定のディスクの確認先 |
| `inspect_queue` | サービスキューの確認 | 引数なし。実行側が持つ所定のサービスキューの確認先 |

引数の範囲は[段1の候補定義](tests/fixtures/disk-pressure.json)に従います。段0の検証と確信度判定を通った `safe` の候補について、固定された ID と空の引数だけを自動実行の対象にします。対象パスやキュー名を指定する引数、状態を変更する対処は自動実行の対象外です。リクエストの候補スキーマやモデル出力に項目を追加しても、この範囲は広がりません。範囲の変更には所有者の承認と ADR の追補が必要です。

組み込み側は、所定の確認先だけを読み取る実行側を用意します。実行側の `async inspect_disk()` と `async inspect_queue()` は引数を受け取らず、成功時は JSON 化できる結果を返し、失敗時は例外を送出します。呼び出し側が信頼する実行側を明示的に渡すと自動実行が有効になります。切り戻すには次の診断から `inspector` を省略するか、段1の `propose` を呼びます。CLI は段1の入口です。

```python
report = await service.diagnose(incident, inspector=read_only_inspector)
report = await service.diagnose(incident)  # 提案のみに切り戻す
```

自動実行を許可した判断は、呼び出し前に `automation.status = "dispatch_authorized"` として永続化します。監査の永続化に失敗した場合、実行側は呼び出されません。呼び出した場合は、結果または失敗の種別を別の監査レコードに記録し、`decision_record_id` で元の判断と結び付けます。許可レコードだけが残る場合は、結果を確認できない状態です。

自動実行を有効にした場合、呼び出し側は `execution` で実行結果、見送り、または許可範囲外の理由を確認できます。成功時の `response.selected_remediation` は実施済みの判断を示します。呼び出し側で再実行しないでください。範囲外や実行失敗時は人の確認に回します。

試験は `python -m unittest discover -s tests -v` で再現できます。段2の試験ではループバックのランタイムと記録用の実行側を使い、両ランブックの呼び出し、監査記録の関連付け、拒否と縮退、提案のみへの切り戻しを確認します。

## 段3の接続と切り戻し

[段3の切り替え手順](docs/stage3-cutover.md)に従い、分類を TypeSafe から自前分類へ移した後、生成を llama.cpp から Sigil ネイティブ推論へ切り替えます。分類の接続先と生成 CLI の呼び出しは共通で、バックエンドの設定から切り戻せます。
