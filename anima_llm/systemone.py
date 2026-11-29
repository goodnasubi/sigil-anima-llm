"""Serve the stage-0 System One contract on the local host."""

import argparse
import asyncio
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path

from .classification import ClassificationError, ClassificationService, SelfHosted, TypeSafe
from .contract import json_text, parse_json


def handler_for(service, token):
    bearer = ("Bearer " + token).encode()

    class SystemOneHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                if self.path != "/v1/systemone":
                    raise ClassificationError(404, "not_found", "unknown route")
                supplied = self.headers.get("Authorization", "").encode()
                if not hmac.compare_digest(supplied, bearer):
                    raise ClassificationError(401, "unauthorized", "invalid bearer token")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32 * 1024 * 1024:
                    raise ValueError("invalid content length")
                request = parse_json(self.rfile.read(length).decode("utf-8"))
                body = asyncio.run(service.classify(request))
                status = 200
            except ClassificationError as error:
                status = error.status
                body = {"error": {"code": error.code, "message": str(error)}}
            except (ValueError, RecursionError):
                status = 422
                body = {"error": {"code": "invalid_schema", "message": "invalid JSON request"}}
            encoded = json_text(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return SystemOneHandler


def load_classification(config):
    backend = config["backend"]
    timeout = config.get("timeout_seconds", 10)
    if backend == "typesafe":
        adapter = TypeSafe(os.environ["TYPESAFE_API_KEY"])
    elif backend == "selfhost":
        from .native import load_native

        adapter = SelfHosted(load_native(config["native"], timeout), model="anima-cls-v1")
    else:
        raise ValueError("unsupported classification backend")
    return ClassificationService(adapter, timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    try:
        token = os.environ["ANIMA_SYSTEMONE_TOKEN"]
        if not token.strip():
            raise ValueError("ANIMA_SYSTEMONE_TOKEN must be nonempty")
        config = parse_json(args.config.read_text(encoding="utf-8"))
        service = load_classification(config)
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(service, token)) as server:
            server.serve_forever()
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.exit(2, f"Could not start System One: {error}\n")


if __name__ == "__main__":
    main()
