# 段3の切り替えと切り戻し

[ADR 0070 の決定 2](https://github.com/goodnasubi/sigil/blob/7b34fae86e95624e26fb86a4d3c77a0af54a9de6/docs/decisions/0070-anima-llm-stage-plan.md#決定-2--実装段の分割と完了条件) に従い、分類を先に切り替え、その後に生成を切り替える。設定の読み込み時にバックエンドが決まる。各切り替え後に同じ入力を送り、応答を確認する。生成では監査レコードの `decision_source` と `model_metadata` も確認する。

[段1の再現手順](stage1-evidence.md#再現手順)の量子化重みを使う。自前分類と C 案に共通の CPU 用依存ライブラリをインストールする。

```sh
python -m pip install -r requirements-native.txt
```

## 分類

同じローカルアドレス、Bearer トークン、`POST /v1/systemone`、[段0の分類リクエスト](classification-contract.md)を使う。サービス起動時にローカル認証用の `ANIMA_SYSTEMONE_TOKEN` を設定する。暫定バックエンドでは `TYPESAFE_API_KEY` も設定する。

```sh
python -m anima_llm.systemone --config classification.json --port 8080
```

暫定設定は `{"backend":"typesafe"}`。自前分類に切り替えるときは以下の設定でサービスを再起動する。切り戻すときは暫定設定に戻して再起動する。

```json
{
  "backend": "selfhost",
  "timeout_seconds": 60,
  "native": {
    "weights_path": "/absolute/path/to/qwen3.gguf",
    "weights_sha256": "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
    "context_window_tokens": 4096
  }
}
```

論理モデル名の省略、`anima-systemone`、旧物理名は接続層で現在のバックエンドに解決する。TypeSafe の公開 API では Noul の指示を `instructions`、Score の基準を 0 起点のリストで渡す。TypeSafe の Noul では肯定確率の補数を否定確率とし、根拠が十分かを別問で判定して確信度とする。Score は元のスケールに戻して期待値を計算する。11〜255 段階の Score は TypeSafe の Choice で各段階を評価する。

自前分類は Qwen3 の候補トークンのスコアから分布を得る。確信度は根拠の十分さを別に推定し、選択肢の提示順を逆にしたときに判定が揺れるほど下げる。接続層はどちらのバックエンドでも選択肢、確率分布、期待値と確信度を検証してから返す。分類の期限は既定で10秒。複数問をまとめて評価する場合は実機の応答時間に合わせて設定する。実行中のワーカーがある場合、追加の自前分類は 500 を返す。推論環境の文脈長やルーブリックの容量を超えた場合も 500 を返す。

## 生成

分類の切り替えを確認した後、[段1の生成設定](stage1-evidence.md#再現手順)の `decision_source.provider` を `sigil-native`、`decision_source.runtime_version` を `sigil-native-qwen3-v1` に変更する。インスタンス ID は実行環境を識別できる値に更新する。重み情報と入出力は共通で、C 案は `url` を参照しない。実測時の `timeout_seconds` は 90 秒。重みの展開と CPU での生成時間を含めて設定する。4096 トークン以内の文脈を扱う。次の CLI は両方の設定で使える。

```sh
python -m anima_llm --config config.json --audit-dir audit tests/fixtures/disk-pressure.json
```

A 案へ戻すには llama.cpp を起動し、`url` と A 案の `decision_source` を含む設定を復元する。組み込み側は同じ `load_service` と `propose` または `diagnose` を使う。検証、確信度による遮断、監査、段2で許可された読み取り専用の実行範囲は共通の接続層で扱う。

C 案は GGUF のトークナイザーと量子化重みを読み、Sigil 側で Qwen3 のトークン生成を行う。ワーカー内で重みを FP32 に展開して NumPy の CPU 演算を使う。初回の重み読み込みと展開は推論時間に含まれ、数 GiB のメモリが必要となる。ワーカーはリクエスト単位で起動し、期限切れ時は停止する。

## 検証結果

Codex Cloud の Linux 6.18.57 x86_64、AMD EPYC 9V74、2 CPU 相当・8 GiB の cgroup 上限、Python 3.12.14 で実測した。GPU は使用していない。重みは段1と同じ Qwen3-0.6B Q4_K_M。A 案は llama.cpp `b6800-0398752d`、C 案は `sigil-native-qwen3-v1` と `requirements-native.txt` の版を使用した。

同じ診断リクエストと CLI コマンドで、生成を A → C → A と切り替えた。正常系はいずれも `inspect_disk` を提案して人へ回した。C 案のタイムアウト試行では提案なしでエスカレーションした。

| 試行 | 接続層の計測値 | 監査レコード |
| --- | ---: | --- |
| 切り替え前 A | 5,571 ms | [A での提案](evidence/stage3/a-before.json) |
| 切り替え後 C | 33,263 ms | [C での提案](evidence/stage3/c-normal.json) |
| C の期限を 0.5 秒に設定 | 505 ms | [C のタイムアウト](evidence/stage3/c-timeout.json) |
| 切り戻し後 A | 7,934 ms | [切り戻し後の提案](evidence/stage3/a-rollback.json) |

`python -m unittest discover -s tests -v` で11件合格。分類は同じ HTTP 呼び出しで、Noul／Choice／Score、論理名と互換名、400／422／500、認証失敗、期限切れ、確率分布エラーを検証した。生成は同じ CLI から A／C の各アダプターを通し、正常系・検証失敗・低確信・タイムアウト・監査記録を検証した。再現可能な障害試験には TypeSafe の HTTP 応答、llama.cpp のループバックサーバー、C 案のワーカー出力のテスト用実装を使った。

分類は同じローカル URL と Bearer トークンで TypeSafe → 自前 → TypeSafe と切り替えた。「ディスク利用率 90% 超を警告とし、実測値は 95%」を本文に置き、Noul（警告の有無）、Choice（ディスク／CPU）、Score（1 正常・2 警告・3 重大）を一度に送った。全試行で HTTP 200 と3種類の分布を確認した。所要時間は順に 0.467 秒、28.133 秒、0.309 秒だった。自前分類の Score は期待値 2.994、確信度 0.253 で、警告を示す期待値 2 に対して過大だった。分類の確信度は実運用向けに校正していない。
