# 段1のモデル選定と実測

## 実行環境と版

| 項目 | 確認値 |
| --- | --- |
| 実測日 | 2026-11-29 JST |
| 実行環境 | Codex Cloud、Linux 6.18.57 x86_64、Intel Xeon Platinum 8573C、3 vCPU 可視・2 CPU 相当の cgroup quota、GPU 未使用 |
| 呼び出し側 | Python 3.12.14、httpx 0.28.1、jsonschema 4.26.0 |
| ランタイム | llama.cpp `b6800-0398752d`、Ubuntu x64 バイナリの SHA-256 `1acbf4a98ef27642f09b121def84144dde77b773f1dd6bfd6f131a370c81f7cf` |
| 採用重み | Unsloth Qwen3-0.6B GGUF、Q4_K_M、396,705,472 バイト |
| 配布版 | Docker Hub `ai/qwen3:0.6b-q4_K_M`、OCI マニフェスト `sha256:34d2ca5e0ab03487bd1883013f2aca671fc5440dfa6dbacf9e439ef677ca0626` |
| 重み SHA-256 | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| 実測設定 | CPU 2 スレッド、1 スロット、4096 コンテキスト、思考モード無効、温度 0、出力上限 256 トークン、タイムアウト 30 秒 |

CPU で構造化出力を生成でき、同じ障害入力で妥当な候補を提示できた Qwen3-0.6B Q4_K_M を段1に採用した。候補の SmolLM2-360M-Instruct Q4_K_M は初期試行で 30 秒以内に応答を取得できなかった。初期試行ではプロンプトや CPU スレッド設定が異なり、同条件での性能差は評価していない。採用時の品質確認は合成したディスク逼迫の1ケースに限る。確信度はモデルの出力値であり、実運用での校正値ではない。

## 重みの権利確認

Docker Hub の OCI マニフェストの `ai.model.repo` は `unsloth/Qwen3-0.6B-GGUF` を指し、重みレイヤーの SHA-256 が実際に取得した GGUF と一致した。Qwen の基盤重みと Unsloth の量子化配布の両方で Apache License 2.0 の表示を確認した。段1で行うローカル推論と評価は同ライセンスの利用許諾の範囲に含まれる。リポジトリと PR には重みを同梱せず、取得元とハッシュを記録する。再配布する場合は同ライセンス第4節の条件に従い、ライセンス本文や該当する通知を引き継ぐ。[Qwen の基盤重みの LICENSE](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE) · [Unsloth の量子化モデルカード](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) · [Docker Hub の配布元](https://hub.docker.com/r/ai/qwen3)

## 再現手順

[llama.cpp b6800](https://github.com/ggml-org/llama.cpp/releases/tag/b6800) の `llama-b6800-bin-ubuntu-x64.zip` を展開する。公開 OCI レジストリから、記録したマニフェストの重みレイヤーを取得する。

```sh
set -eu
registry=https://registry-1.docker.io/v2/ai/qwen3
manifest=sha256:34d2ca5e0ab03487bd1883013f2aca671fc5440dfa6dbacf9e439ef677ca0626
weights=ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
token=$(curl -fsS 'https://auth.docker.io/token?service=registry.docker.io&scope=repository:ai/qwen3:pull' | jq -er .token)
curl -fsS -H "Authorization: Bearer $token" \
  -H 'Accept: application/vnd.oci.image.manifest.v1+json' "$registry/manifests/$manifest" \
  | jq -e --arg weights "sha256:$weights" \
    '.annotations["ai.model.repo"] == "unsloth/Qwen3-0.6B-GGUF" and any(.layers[]; .digest == $weights)'
curl -fsSL -H "Authorization: Bearer $token" "$registry/blobs/sha256:$weights" -o qwen3.gguf
printf '%s  qwen3.gguf\n' "$weights" | sha256sum -c -
unset token
```

`llama-server` と同梱の共有ライブラリがあるディレクトリを `runtime_dir` に指定する。

```sh
LD_LIBRARY_PATH="$runtime_dir" "$runtime_dir/llama-server" \
  -m "$PWD/qwen3.gguf" --host 127.0.0.1 --port 17931 \
  -t 2 -c 4096 -np 1 --no-warmup --jinja --chat-template-kwargs '{"enable_thinking":false}'
```

起動後、`curl -fsS http://127.0.0.1:17931/health` が `{"status":"ok"}` を返すことを確認する。次の設定を `config.json` として保存し、重みへの絶対パスと実行インスタンスの情報を環境に合わせる。接続層は重みファイルのハッシュと、ランタイムが報告する重みパス・ビルド版・コンテキスト長を照合する。

```json
{
  "url": "http://127.0.0.1:17931",
  "weights_path": "/absolute/path/to/qwen3.gguf",
  "decision_source": {
    "provider": "llama.cpp",
    "runtime_version": "b6800-0398752d",
    "instance_id": "codex-cloud-qwen3-17931",
    "host_environment": "Codex Cloud"
  },
  "model_metadata": {
    "model_name": "Qwen3-0.6B",
    "weights_version": "sha256:34d2ca5e0ab03487bd1883013f2aca671fc5440dfa6dbacf9e439ef677ca0626",
    "weights_sha256": "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
    "quantization": "Q4_K_M",
    "context_window_tokens": 4096
  }
}
```

```sh
.venv/bin/python -m anima_llm --config config.json --audit-dir audit tests/fixtures/disk-pressure.json
```

## 試験

`python -m unittest discover -s tests -v` はループバック上のテスト用 HTTP サーバーを使い、実際のアダプターと接続層を通す。高確信で妥当な候補と、形式不正、未知の候補、引数スキーマ違反、数値型違反、通常・破壊的操作の低確信、タイムアウトを検証した。各ケースの HTTP 呼び出しは `GET /props` と `POST /v1/chat/completions` の各1回で、ランブック実行呼び出しは0回。全ケースでエスカレーションと監査ファイルの永続化を確認した。低確信では候補を表示せず、監査に元のモデル提案と適用閾値を記録した。

## 実測結果

`latency_ms` は接続層が計測したランタイム照合から生成応答受信までの経過時間。CLI 起動、重みハッシュ計算、監査ファイルの書き込みは計測外。連続実行では llama.cpp のプロンプトキャッシュが有効。

| 試行 | 応答時間 (ms) | 結果 | 監査 |
| --- | ---: | --- | --- |
| 1 | 9689.303 | 検証合格・inspect_disk 提示 | [監査レコード](evidence/stage1/4e32b125-fd07-40d5-ac29-4d9a8415d623.json) |
| 2 | 9904.851 | 検証合格・inspect_disk 提示 | [監査レコード](evidence/stage1/4d63cb54-b71b-46fa-b0cf-fd661487a9c7.json) |
| 3 | 10007.659 | 検証合格・inspect_disk 提示 | [監査レコード](evidence/stage1/412f4628-7f07-4954-9aae-1de2abd2bf9a.json) |
| timeout | 502.747 | 0.50 秒の期限で縮退 | [監査レコード](evidence/stage1/642a368a-0c2b-46d8-a25c-2dd7895df800.json) |

通常の3回とも確信度は 0.95、適用閾値は 0.70。段0の応答は `escalate_to_human` で `runbook_id: null` と `runbook_parameters: {}` を返し、レビュー欄に `inspect_disk` を表示した。監査にはモデルの元の `execute_runbook`、候補と引数、`decision_adopted: false` を保存した。タイムアウトでは候補なしのエスカレーションを表示し、監査に `fallback_reason: "timeout"` を保存した。[通常の CLI 出力](evidence/stage1/review-1.json) · [タイムアウト時の CLI 出力](evidence/stage1/review-timeout.json)
