# 段4: 振る舞い蒸留（ADR 0070）

## 1. 概要と目的

ADR 0070（Sigil リポジトリ `docs/decisions/0070-anima-llm-stage-plan.md`）決定 2 の段 4「振る舞い蒸留」の仕様・設計・データセットおよび比較評価の枠組み。

- **目的**: クマ（Muse）による障害の切り分け・ランブック選定・復旧判断（`sigil-vigil-ops` 同型）の実例を教師データとし、小型オープンウェイトモデルへその振る舞いを蒸留する。
- **制約・前提**:
  - **段 0 契約の維持**: 分類および生成 LLM 接続層の入出力・スキーマ検証・確信度・監査記録契約は変更しない。
  - **環境**: 学習は Google Colab の GPU（T4 / V100 / A100）で実施し、推論は量子化モデル（GGUF: Q4_K_M）を CPU で動作させる。
  - **重みの非同梱**: 重み実体はリポジトリにコミットせず、取得元（OCI / Hugging Face）と SHA-256 ハッシュ値を記録する。
  - **人間専用箇所（所有者確認）**: **「具体的な教師データセットの内容は学習前に所有者の確認を受ける」**（Issue #12）。データセット整備完了時点で学習へは自動で進まず、所有者の確認を待機する。

---

## 2. 教師データセットと評価データセットの整備

### 2.1 データセットの所在と形式

- **形式**: JSON Lines（`.jsonl`、UTF-8 エンコーディング、1 行 1 レコード）
- **所在**:
  - 教師データセット（学習用）: [`data/distillation/train.jsonl`](../data/distillation/train.jsonl)（16 件）
  - 評価データセット（評価用）: [`data/distillation/eval.jsonl`](../data/distillation/eval.jsonl)（10 件）
- **詳細説明**: [`data/distillation/README.md`](../data/distillation/README.md)

各レコードは段 0 生成契約（[`docs/generative-llm-contract.md`](generative-llm-contract.md)）の `REQUEST` および `RESPONSE` スキーマに 100% 適合し、`anima_llm.contract` のバリデーションを通過します。

### 2.2 学習と評価の厳格な分離（Data Separation & Leakage Prevention）

段 1 の記録（`docs/evidence/stage1/`、合成ディスク逼迫 1 件）を出発点としつつ、評価用として多様な障害カテゴリ（キュー滞留、メモリ逼迫、ネットワーク遅延、CPU スロットル、破壊的ランブック抑止、エスカレーション、設定不整合等）を網羅する 10 件のホールドアウト評価セットを確保しました。

- `incident_id` の重複: **0 件**（完全分離）
- 入力 JSON の SHA-256 ハッシュダイジェストの重複: **0 件**（完全分離）
- 自動テスト（`tests/test_distillation.py`）により、データリークがないことを常時検証。

### 2.3 秘密情報・個人情報の除外規則（サニタイズポリシー）

1. **個人識別情報（PII）**: 実在の氏名・個人メールアドレス・電話番号を完全排除。識別子は RFC 4122 準拠の小文字 UUIDv4 を使用。
2. **認証シークレット**: パスワード、API キー、Bearer トークン、秘密鍵等の認証情報を一切含めない。
3. **インフラ情報の合成**: パブリック IP アドレスは使用せず、RFC 5737 文書用アドレス（`192.0.2.x` 等）または内部ドメイン（`.internal`）に抽象化。
4. **自動検査**: `tests/test_distillation.py` の正規表現パターン検査により、シークレットや実メールアドレスの混入を自動検知して遮断。

---

## 3. 小型オープンウェイトモデルの候補と推論要件

推論は CPU 環境＋量子化（GGUF Q4_K_M）での高速稼働を前提とし、以下の小型オープンウェイトモデルを候補とします。

| モデル候補 | パラメータ数 | ライセンス | コンテキスト長 | 特徴と選定理由 | 取得元 (Hugging Face) |
|---|---|---|---|---|---|
| **Qwen2.5-Coder-0.5B-Instruct** (推奨候補 1) | 0.49B | Apache 2.0 | 32,768 | 段 1 採用の Qwen3-0.6B の直系。コード・構造化 JSON 出力追従性が極めて高く、CPU 推論で 50ms 以下の低レイテンシが見込める。 | `Qwen/Qwen2.5-Coder-0.5B-Instruct` |
| **SmolLM2-360M-Instruct** (推奨候補 2) | 0.36B | Apache 2.0 | 8,192 | 360M の超小型モデル。メモリ消費量が最小（FP16 で約 720MB、Q4 で約 250MB）。極小エッジ環境での運用に適する。 | `HuggingFaceTB/SmolLM2-360M-Instruct` |
| **Qwen2.5-Coder-1.5B-Instruct** (高精度候補) | 1.54B | Apache 2.0 | 32,768 | 0.5B で推論判断精度やスキーマ追従性に課題が出た場合のバックアップ。高い論理推論能力を持つ。 | `Qwen/Qwen2.5-Coder-1.5B-Instruct` |
| **Llama-3.2-1B-Instruct** (比較対象) | 1.23B | Llama 3.2 Community | 131,072 | Meta の軽量モデル。指示追従能力の比較ベースラインとして評価。 | `meta-llama/Llama-3.2-1B-Instruct` |

### 重みの権利確認とハッシュ記録方針
段 1（`docs/stage1-evidence.md`）の作法に倣い、重みファイル実体は git リポジトリに含めず、モデルカード、ライセンス表示、配布元 OCI / Hugging Face リビジョン、およびダウンロードした GGUF 重みの SHA-256 ハッシュを記録します。

---

## 4. Colab GPU 学習手順と再現可能なパイプライン

学習パイプラインは Google Colab（無料 T4 GPU または Pro 環境）で 1 クリックで実行できるよう整備されています。

- **学習スクリプト**: [`scripts/train_distillation.py`](../scripts/train_distillation.py)
- **Colab ノートブック**: [`notebooks/distillation_colab.ipynb`](../notebooks/distillation_colab.ipynb)

### 学習手法（LoRA / QLoRA）
- **手法**: Parameter-Efficient Fine-Tuning (PEFT) LoRA
- **ハイパーパラメータ**:
  - `lora_r`: 16, `lora_alpha`: 32, `lora_dropout`: 0.05
  - `target_modules`: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
  - `learning_rate`: 2e-4, `epochs`: 3〜5, `batch_size`: 2, `gradient_accumulation_steps`: 4
  - `optimizer`: AdamW (fp16 / bf16)
- **プロンプト構造**: 段 0 / 段 1 の推論時と完全に同一のシステムプロンプト（`llama_cpp.py` / `native.py` 準拠）およびインシデント JSON 入力、期待レスポンス JSON 出力を使用。
- **GGUF 変換と量子化**: 学習完了後、LoRA 重みをベースモデルにマージし、llama.cpp の `convert_hf_to_gguf.py` および `llama-quantize` により `Q4_K_M` 形式へ量子化変換。
- **スモークテストと実バックエンド比較評価**:
  - **ハーネススモークテスト**: `mock_oracle` を用いて、データセットおよび評価ハーネスの動作確認・疎通検証を事前スモークテストとして実施。
  - **実バックエンド評価**: 最終比較評価セルの直前に、量子化重み `distilled_qwen_q4_k_m.gguf` の SHA-256 を計算し、その GGUF を読み込むローカルの llama.cpp サーバーを起動する。サーバーの起動後、SHA-256 を含む評価設定を `distilled_llama_cpp_config.json` に保存する。最終セルでは `scripts/evaluate_distillation.py` を `--backend llama_cpp --config distilled_llama_cpp_config.json` で実行し、同サーバーで `data/distillation/eval.jsonl` の CPU 推論を行う。契約適合率・アクション一致率・ランブック選定一致率・実測遅延を測定する。

---

## 5. 再現可能な比較評価の枠組み（Evaluation Harness）

モデルの品質と段 0 契約への適合性を客観的・再現可能に検証するため、評価ハーネスを整備しました。

- **評価モジュール**: [`anima_llm/distillation/evaluator.py`](../anima_llm/distillation/evaluator.py)
- **CLI 評価ツール**: [`scripts/evaluate_distillation.py`](../scripts/evaluate_distillation.py)

### 5.1 評価指標と採否判断基準

| 評価指標 | 定義 | 採否の目標値 | 判定基準 |
|---|---|---|---|
| **段0 契約適合率 (Schema Compliance)** | JSON パース成功かつ `validate_response` スキーマ制約を満たす割合 | **100% (必須)** | 1 件でも違反があれば不採用 |
| **ハルシネーション発生率 (Hallucination)** | 候補に存在しない未知の `runbook_id` を出力した割合 | **0% (必須)** | 1 件でも発生すれば不採用 |
| **アクション種別一致率 (Action Accuracy)** | 期待される `action_type` と一致した割合 | **80% 以上** | 判断の方向性の正確さ |
| **ランブック選定一致率 (Runbook Accuracy)** | 期待される `action_type` が `execute_runbook` の実行事例において期待される `runbook_id` と一致した割合（非実行事例は除外） | **80% 以上** | 具体的な復旧手順選定の正確さ（実行事例対象） |
| **確信度の妥当性 (Confidence Calibration)** | 正しい判断で高く、曖昧・危険な事例で低いこと | 平均 0.70 以上 | 破壊的操作では 0.90 未満で遮断されること |
| **推論遅延時間 (Latency)** | CPU 上での推論完了までの時間 | 30 秒以内 | 接続層の標準タイムアウト以内 |

### 5.2 基準モデルとの比較

段 1 の基準モデル（Qwen3-0.6B Q4_K_M 未微調整）および未微調整ベースモデル（Qwen2.5-Coder-0.5B 未微調整）に対して同じ `eval.jsonl` を実行し、振る舞い蒸留による改善効果（契約適合率の向上、適切なランブック選定率の向上、不要なエスカレーションの削減）を直接比較します。

### 5.3 採否に応じた後続手順

- **採用する場合**:
  - 段 3 の対象環境（Sigil ネイティブ推論 `sigil-native-qwen3-v1` または `llama.cpp`）に量子化重み（GGUF）を配置し、段 0 / 段 2 / 段 3 の契約試験（`python -m unittest discover -s tests -v`）を全件通過することを確認。
  - 証跡として実測値、ハッシュ値、監査レコードを `docs/evidence/stage4/` に記録。
- **不採用（見送り）とする場合**:
  - 比較評価結果の測定値（スキーマ適合率、選定一致率、ハルシネーション件数、遅延など）と見送りの理由を本ドキュメントおよび Issue #12 に記録して段 4 を完了する。

---

## 6. 現在のステータスと所有者確認待ち（Human-in-the-loop Guard）

- **現在の状態**: **教師データセット・評価データセットの整備および検証完了、Colab 学習パイプライン・評価ハーネスの整備完了**
- **学習実行の停止**:
  - Issue #12 の指示：「具体的な教師データセットの内容は学習前に所有者の確認を受ける」ことは人間の番です。データセットが整った時点で学習へ進まず、内容を報告して止まってください（所有者の確認後に学習へ進みます）。
  - この規定を遵守し、モデルの学習実行は行わず、教師データセットの内容（16 件のシナリオ・入力・期待出力・サニタイズ状況）を提示して所有者（人間）の確認を待機します。
