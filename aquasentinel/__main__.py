"""CLI entry point: chat once, run an interactive demo, or serve the API."""

from __future__ import annotations

import argparse
import json
import os

from .agents.router import AquaSentinelSystem


def main() -> None:
    parser = argparse.ArgumentParser(description="AquaSentinel AI")
    parser.add_argument("message", nargs="*", help="One natural-language request")
    parser.add_argument("--thread", default="demo", help="Persistent conversation thread")
    parser.add_argument("--serve", action="store_true", help="Run the FastAPI service")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.serve:
        import uvicorn

        certfile = os.getenv("AQUASENTINEL_TLS_CERTFILE")
        keyfile = os.getenv("AQUASENTINEL_TLS_KEYFILE")
        if bool(certfile) != bool(keyfile):
            parser.error("Set both AQUASENTINEL_TLS_CERTFILE and "
                         "AQUASENTINEL_TLS_KEYFILE, or neither.")
        uvicorn.run(
            "aquasentinel.api:app", host="127.0.0.1", port=args.port, reload=False,
            ssl_certfile=certfile, ssl_keyfile=keyfile,
        )
        return
    system = AquaSentinelSystem()
    if args.message:
        try:
            print(json.dumps(system.invoke(" ".join(args.message), thread_id=args.thread),
                             indent=2, default=str))
        finally:
            system.memory.close()
        return
    print("AquaSentinel AI is ready. Type 'quit' to stop.")
    try:
        while True:
            message = input("You: ").strip()
            if message.casefold() in {"quit", "exit"}:
                break
            if not message:
                continue
            print("System:", system.invoke(message, thread_id=args.thread)["answer"])
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        system.memory.close()
    print("AquaSentinel AI stopped.")


if __name__ == "__main__":
    main()
