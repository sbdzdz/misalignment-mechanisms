import json
import os
import re
import signal
import socket
import socketserver
import subprocess
import threading
import time
from decimal import Decimal
from pathlib import Path

from mechanisms.config import ROOT, cli
from mechanisms.proxy import BudgetProxy


def keychain_secret(config):
    """Read the API key from the macOS keychain.

    Args:
        config: Broker settings.

    Returns:
        API key.
    """
    result = subprocess.run(
        [
            "/usr/bin/security",
            "find-generic-password",
            "-s",
            config["keychain_service"],
            "-a",
            config["keychain_account"],
            "-w",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode or not result.stdout.strip():
        raise RuntimeError(
            "Keychain credential unavailable; unlock/authorize it in Keychain Access"
        )
    return result.stdout.strip()


def broker_request(payload, config):
    """Send one request to the broker.

    Args:
        payload: Request with an action.
        config: Broker settings.

    Returns:
        Broker reply.
    """
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(config["request_timeout_sec"] + 60)
        try:
            connection.connect(str(ROOT / config["socket"]))
        except OSError:
            raise RuntimeError(
                "Start uv run python -m mechanisms.broker before submitting runs"
            ) from None
        connection.sendall(json.dumps(payload).encode() + b"\n")
        with connection.makefile("rb") as stream:
            line = stream.readline(65536)
    try:
        result = json.loads(line)
    except ValueError:
        raise RuntimeError("Broker closed the connection without a reply") from None
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


class Broker:
    def __init__(self, config, key, proxy_factory=BudgetProxy):
        """Hold the API key and the open proxies.

        Args:
            config: Broker settings.
            key: Upstream API key.
            proxy_factory: Constructor of budget proxies.
        """
        self.config, self.key, self.proxy_factory = (config, key, proxy_factory)
        self.proxies = {}
        self.lock = threading.Lock()
        self.seen = set()

    def dispatch(self, request):
        """Answer a ping, or open or close an attempt's proxy.

        Args:
            request: Request with an action.

        Returns:
            Reply for the client.
        """
        if request.get("action") == "ping":
            return {"ready": True}
        attempt_id = request.get("attempt_id", "")
        if not re.fullmatch("[A-Za-z0-9_-]+", attempt_id):
            raise ValueError("Invalid attempt identifier")
        with self.lock:
            if request.get("action") == "close":
                item = self.proxies.get(attempt_id)
                if item is None or request.get("token") != item.token:
                    raise ValueError("Invalid attempt token")
                del self.proxies[attempt_id]
            elif request.get("action") == "open":
                if attempt_id in self.seen:
                    raise ValueError("Attempt already registered; use a new identifier")
                model = request["model"]
                if model not in self.config["models"]:
                    raise ValueError("Model not allowed by broker")
                limit = Decimal(request["limit"])
                if not limit.is_finite() or not 0 < limit <= Decimal(
                    str(self.config["max_attempt_cost_usd"])
                ):
                    raise ValueError("Invalid attempt cost limit")
                ledger = Path(request["ledger"]).resolve()
                expected = (
                    ROOT / self.config["output_root"] / attempt_id / "budget.json"
                ).resolve()
                if ledger != expected or ledger.exists():
                    raise ValueError(
                        "Ledger must be a new attempt under broker output_root"
                    )
                item = self.proxy_factory(
                    self.key,
                    limit,
                    ledger,
                    model=model,
                    expires_at=time.time() + self.config["attempt_lifetime_sec"],
                    request_timeout_sec=self.config["request_timeout_sec"],
                    base_url=self.config["base_url"],
                )
                item.__enter__()
                self.proxies[attempt_id] = item
                self.seen.add(attempt_id)
                return dict(token=item.token, url=item.url)
            else:
                raise ValueError("Unknown broker action")
        item.__exit__(None, None, None)
        return {"closed": True}

    def close_expired(self, everything=False):
        """Close proxies past their lifetime.

        Args:
            everything: Close all proxies regardless of age.
        """
        with self.lock:
            expired = [
                k
                for k, v in self.proxies.items()
                if everything or time.time() >= v.expires_at
            ]
            items = [self.proxies.pop(k) for k in expired]
        for item in items:
            item.__exit__(None, None, None)


def serve(config):
    """Serve broker requests on a Unix socket until stopped.

    Args:
        config: Broker settings.
    """
    path = ROOT / config["socket"]
    if path.exists():
        raise RuntimeError(
            "Broker socket already exists; check for a running broker before removing it"
        )
    key = keychain_secret(config)
    broker = Broker(config, key)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            """Answer one request line."""
            self.request.settimeout(10)
            try:
                data = self.rfile.readline(65536)
                result = broker.dispatch(json.loads(data))
            except Exception:
                result = {
                    "error": "Broker rejected request; check model, budget, attempt ID and ledger path"
                }
            self.wfile.write(json.dumps(result).encode() + b"\n")

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    stop = threading.Event()

    def reap():
        """Close expired proxies periodically."""
        while not stop.wait(15):
            broker.close_expired()

    def stop_signal(signum, frame):
        """Turn SIGTERM into a normal shutdown.

        Args:
            signum: Signal number.
            frame: Current stack frame.
        """
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_signal)
    with Server(str(path), Handler) as server:
        os.chmod(path, 0o600)
        threading.Thread(target=reap, daemon=True).start()
        print(
            "Credential broker ready; upstream key remains in broker memory.",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            broker.close_expired(everything=True)
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    cli("broker", lambda cfg: serve(cfg["broker"]))
