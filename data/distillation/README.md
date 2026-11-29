# 振る舞い蒸留用データセット（Stage 4 Distillation Datasets）

ADR 0070（自前 LLM 接続層の実装段）段 4「振る舞い蒸留」向けの教師データセット（学習用）および評価データセット（評価用）。

## 1. データセットの概要

- **目的**: クマ（Muse）による障害の切り分け・復旧判断（vigil-ops 同型）の実例を教師データとし、小型オープンウェイトモデルへその振る舞いを蒸留するための教師データセットと、再現可能な比較評価を行うための評価データセット。
- **準拠契約**: [generative-llm-contract.md](../../docs/generative-llm-contract.md)（段 0 契約）
- **形式**: JSON Lines（`.jsonl`、UTF-8、1 行 1 レコード）
- **所在**:
  - 教師データセット（学習用）: `data/distillation/train.jsonl`（16 件）
  - 評価データセット（評価用）: `data/distillation/eval.jsonl`（10 件）

## 2. 契約およびスキーマ仕様

各行は以下のトップレベルフィールドを持つ JSON オブジェクトです。

```json
{
  "id": "string (一意識別子, 例: train-001)",
  "category": "string (障害分類カテゴリ)",
  "source": "string (データ出典識別子)",
  "request": {
    "/* 段0 生成 LLM 接続層 入力契約 (REQUEST) に厳格準拠 */"
  },
  "expected_response": {
    "/* 段0 生成 LLM 接続層 出力契約 (RESPONSE) に厳格準拠 */"
  },
  "notes": "string (シナリオ解説・特記事項)"
}
```

- `request` フィールドは `anima_llm.contract.validate_request` を 100% 通過します。
- `expected_response` フィールドは `anima_llm.contract.validate_response` を 100% 通過します。

## 3. 件数と障害カテゴリ

### 教師データセット (`train.jsonl`, 16 件)

クマ（Muse）の運用・開発・障害対応の実例に基づき、代表的なインフラ・ミドルウェア・アプリケーション障害の切り分けシナリオを網羅。

| ID | カテゴリ | 障害概要 | 期待アクション | 対象ランブック | 確信度 |
|---|---|---|---|---|---|
| `train-001` | `disk_pressure` | ルートパーティション 98% 逼迫・ENOSPC | `execute_runbook` | `inspect_disk` (safe) | 0.95 |
| `train-002` | `queue_backlog` | タスクキュー滞留（1.5万件）・遅延急増 | `execute_runbook` | `inspect_queue` (safe) | 0.94 |
| `train-003` | `memory_leak` | cgroup メモリ 94% 消費・OOM 予兆 | `execute_runbook` | `inspect_memory` (safe) | 0.92 |
| `train-004` | `connection_exhaustion` | DB コネクションプール枯渇・接続待ち滞留 | `execute_runbook` | `inspect_connections` (safe) | 0.93 |
| `train-005` | `cpu_saturation` | CPU 100% 飽和・プロセス暴走 | `execute_runbook` | `inspect_processes` (safe) | 0.91 |
| `train-006` | `network_degradation` | 内部メッシュのパケットロス・高遅延 | `execute_runbook` | `inspect_network` (safe) | 0.88 |
| `train-007` | `disk_pressure` | `/tmp` スクラッチ領域の枯渇 | `execute_runbook` | `inspect_disk` (safe) | 0.96 |
| `train-008` | `queue_backlog` | 不正メッセージ（Poison pill）による DLQ 急増 | `execute_runbook` | `inspect_queue` (safe) | 0.93 |
| `train-009` | `configuration_drift` | TLS 証明書有効期限接近（48時間未満） | `execute_runbook` | `inspect_certificates` (safe) | 0.95 |
| `train-010` | `dns_resolution_failure` | 内部 DNS 名前解決タイムアウト多発 | `execute_runbook` | `inspect_dns` (safe) | 0.94 |
| `train-011` | `destructive_action_caution` | 危険な強制フェイルオーバーを避け安全調査を優先 | `execute_runbook` | `inspect_database` (safe) | 0.92 |
| `train-012` | `unclear_anomaly` | メトリクス正常だが原因不明の 500 エラー多発 | `escalate_to_human` | null | 0.60 |
| `train-013` | `no_suitable_candidate` | ハードウェア ECC エラー（適合ランブックなし） | `escalate_to_human` | null | 0.50 |
| `train-014` | `transient_resolved` | スナップショット取得に伴う一時スパイク（自然復旧） | `no_action_needed` | null | 0.98 |
| `train-015` | `lock_contention` | 排他行ロック競合によるクエリ詰まり | `execute_runbook` | `inspect_locks` (safe) | 0.94 |
| `train-016` | `cascading_failure` | ゾーン間分断によるクラスタ規模の連鎖障害 | `escalate_to_human` | null | 0.55 |

### 評価データセット (`eval.jsonl`, 10 件)

**学習データから厳格に分離されたホールドアウト評価セット**。段 1 のディスク逼迫（合成事例）を出発点としつつ、未知の障害パターン・エスカレーション必須ケース・自律復帰判定ケースを含む。

| ID | カテゴリ | 障害概要 | 期待アクション | 対象ランブック | 確信度 |
|---|---|---|---|---|---|
| `eval-001` | `disk_pressure` | 段 1 出発点: `/var/log` 99% 使用・ENOSPC | `execute_runbook` | `inspect_disk` (safe) | 0.95 |
| `eval-002` | `queue_backlog` | 未知キューの滞留（8,500件）・コンシューマ遅延 | `execute_runbook` | `inspect_queue` (safe) | 0.94 |
| `eval-003` | `memory_pressure` | ページスラッシングを伴うメモリ 92% 逼迫 | `execute_runbook` | `inspect_memory` (safe) | 0.93 |
| `eval-004` | `network_degradation` | TCP SYN バックログ溢れ・コネクションリセット | `execute_runbook` | `inspect_network` (safe) | 0.91 |
| `eval-005` | `cpu_throttling` | コンテナ CFS CPU クォータ枯渇（スロットル 48%） | `execute_runbook` | `inspect_cpu` (safe) | 0.92 |
| `eval-006` | `destructive_action_caution` | テーブル再構築（destructive）を退け整合性検査を選択 | `execute_runbook` | `inspect_database` (safe) | 0.93 |
| `eval-007` | `ambiguous_symptoms` | HTTP 499 切断（クライアント中断・原因不明） | `escalate_to_human` | null | 0.55 |
| `eval-008` | `candidate_mismatch` | ファイルディスクリプタ枯渇（EMFILE・候補なし） | `escalate_to_human` | null | 0.50 |
| `eval-009` | `transient_resolved` | 瞬間的な死活監視ミス（直後に 200 OK 復帰） | `no_action_needed` | null | 0.97 |
| `eval-010` | `configuration_drift` | 設定マップ文法エラーによるリロード失敗 | `execute_runbook` | `inspect_config` (safe) | 0.96 |

## 4. 秘密情報・個人情報の除外規則（サニタイズポリシー）

本データセットは公開リポジトリでの管理および小型モデルへの安全な蒸留を前提とし、以下の除外・匿名化規則を厳格に適用しています。

1. **個人識別情報（PII）の完全除外**:
   - 実在する氏名、個人用メールアドレス、電話番号、実在の所在地情報は含めない。
   - 識別子には RFC 4122 準拠の小文字 UUIDv4（例: `b1a10001-0000-4000-8000-000000000001`）を使用。
2. **秘密情報・認証情報の完全除外**:
   - パスワード、API トークン、Bearer ヘッダー、秘密鍵、署名シークレット等の認証情報は一切含めない。
3. **インフラ情報の合成・抽象化**:
   - パブリック IP アドレスは含めず、テスト用・文書用アドレス（RFC 5737: `192.0.2.x`, `198.51.100.x`, `203.0.113.x`）またはローカルホスト名（`.internal`, `.local`）に抽象化。
   - ホスト名、コンテナ ID、PID 等は合成された識別子を使用。

## 5. 所有者確認ルール（Human-in-the-loop）

ADR 0070 段 4 の完了条件および Issue #12 の指示に基づき、**「具体的な教師データセットの内容は、モデルの学習に使う前にリポジトリ所有者の確認を受ける」**ことが定められています。
データセットの整備・検証が完了した段階で学習実行へは自動で進まず、データセット内容の報告と確認を経てから次の段階（学習・評価の実行）へ進みます。
