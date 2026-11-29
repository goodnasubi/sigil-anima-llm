"""CLI script to evaluate models on distillation evaluation dataset."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from anima_llm.contract import json_text
from anima_llm.distillation.evaluator import DistillationEvaluator


def resolve_native_config(config: dict) -> tuple[dict, float]:
    """Resolve native runtime configuration from either generation or classification config format."""
    timeout = config.get("timeout_seconds", 90)
    if "native" in config and isinstance(config["native"], dict):
        nested = config["native"]
        model_meta = nested.get("model_metadata") or config.get("model_metadata") or {}
        native_cfg = {
            "weights_path": nested.get("weights_path") or config.get("weights_path"),
            "weights_sha256": nested.get("weights_sha256") or model_meta.get("weights_sha256") or config.get("weights_sha256"),
            "context_window_tokens": nested.get("context_window_tokens") or model_meta.get("context_window_tokens") or config.get("context_window_tokens", 4096),
        }
        timeout = nested.get("timeout_seconds", timeout)
    else:
        model_meta = config.get("model_metadata", {})
        native_cfg = {
            "weights_path": config.get("weights_path"),
            "weights_sha256": model_meta.get("weights_sha256") or config.get("weights_sha256"),
            "context_window_tokens": model_meta.get("context_window_tokens") or config.get("context_window_tokens", 4096),
        }
    if not native_cfg.get("weights_path") or not native_cfg.get("weights_sha256"):
        raise ValueError(
            "Native configuration requires 'weights_path' and 'weights_sha256' "
            "(either at top-level/model_metadata or nested under 'native')"
        )
    return native_cfg, float(timeout)


async def run_evaluation(dataset_path: Path, backend_type: str, config_path: Path = None, output_format: str = "markdown"):
    evaluator = DistillationEvaluator(dataset_path)

    if backend_type == "mock_oracle":
        # Returns the expected response for contract testing
        async def generate_fn(request, diagnosis_id):
            # Find matching expected response
            for record in evaluator.records:
                if record["request"]["incident_id"] == request["incident_id"]:
                    resp = dict(record["expected_response"])
                    resp["diagnosis_id"] = diagnosis_id
                    return json_text(resp)
            raise ValueError("not found")

    elif backend_type == "llama_cpp":
        from anima_llm.llama_cpp import LlamaCpp
        if not config_path or not config_path.exists():
            print("Error: --config required for llama_cpp backend", file=sys.stderr)
            sys.exit(1)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        client = LlamaCpp(
            config["url"],
            config.get("timeout_seconds", 30),
            config["weights_path"],
            config["decision_source"]["runtime_version"],
            config["model_metadata"]["context_window_tokens"],
        )
        generate_fn = client.generate

    elif backend_type == "native":
        from anima_llm.native import load_native
        if not config_path or not config_path.exists():
            print("Error: --config required for native backend", file=sys.stderr)
            sys.exit(1)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        native_cfg, timeout = resolve_native_config(config)
        runtime = load_native(native_cfg, timeout)
        generate_fn = runtime.generate

    else:
        print(f"Unknown backend: {backend_type}", file=sys.stderr)
        sys.exit(1)

    print(f"Evaluating {len(evaluator.records)} cases using backend '{backend_type}'...", file=sys.stderr)
    report = await evaluator.evaluate_service(generate_fn)

    if output_format == "json":
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(report.to_markdown(f"Stage 4 Distillation Evaluation ({backend_type})"))


def main():
    parser = argparse.ArgumentParser(description="Evaluate distillation model against stage-0 contract.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "distillation" / "eval.jsonl",
        help="Path to evaluation dataset JSONL",
    )
    parser.add_argument(
        "--backend",
        choices=["mock_oracle", "llama_cpp", "native"],
        default="mock_oracle",
        help="Backend type to evaluate",
    )
    parser.add_argument("--config", type=Path, help="Config file for llama_cpp or native backend")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown", help="Output format")

    args = parser.parse_args()
    asyncio.run(run_evaluation(args.dataset, args.backend, args.config, args.format))


if __name__ == "__main__":
    main()
