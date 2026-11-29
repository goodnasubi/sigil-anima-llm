"""Read an incident from a file or stdin and print a human review packet."""

import argparse
import asyncio
import math
from pathlib import Path
import sys

from jsonschema import SchemaError

from .contract import json_text, parse_json
from .llama_cpp import LlamaCpp
from .native import RUNTIME_VERSION, NativeRuntime, verify_file
from .proposal import ProposalService


def load_service(config, audit_dir):
    source = config["decision_source"]
    metadata = config["model_metadata"]
    for group, keys in (
        (source, ("provider", "runtime_version", "instance_id", "host_environment")),
        (metadata, ("model_name", "weights_version", "weights_sha256", "quantization")),
    ):
        for key in keys:
            if not isinstance(group[key], str) or not group[key].strip():
                raise ValueError(f"{key} must be a nonempty string")
    if type(metadata["context_window_tokens"]) is not int or metadata["context_window_tokens"] <= 0:
        raise ValueError("context_window_tokens must be a positive integer")
    weights = verify_file(config["weights_path"], metadata["weights_sha256"])
    timeout = config.get("timeout_seconds", 30)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    threshold = config.get("confidence_threshold", 0.70)
    if type(threshold) not in (int, float):
        raise ValueError("confidence_threshold must be numeric")
    provider = source["provider"]
    context_window = metadata["context_window_tokens"]
    if provider == "llama.cpp":
        backend = LlamaCpp(config["url"], timeout, weights, source["runtime_version"], context_window)
    elif provider == "sigil-native":
        if source["runtime_version"] != RUNTIME_VERSION:
            raise ValueError("configured native runtime version does not match")
        backend = NativeRuntime(weights, context_window, timeout)
    else:
        raise ValueError("unsupported generation backend")
    return ProposalService(backend, source, metadata, audit_dir, threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("incident", help="incident JSON path or '-' for standard input")
    args = parser.parse_args()
    try:
        source = sys.stdin.read() if args.incident == "-" else Path(args.incident).read_text(encoding="utf-8")
        request = parse_json(source)
        config = parse_json(args.config.read_text(encoding="utf-8"))
        service = load_service(config, args.audit_dir)
        review = asyncio.run(service.propose(request))
        print(json_text(review, indent=2))
    except (ValueError, TypeError, KeyError, OSError, SchemaError, RecursionError) as error:
        parser.exit(2, f"Human review required. Could not issue a recorded decision: {error}\n")


if __name__ == "__main__":
    main()
