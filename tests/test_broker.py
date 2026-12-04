import socket
import tempfile
import threading
from pathlib import Path

import pytest

from mechanisms.broker import broker_request


def test_missing_reply_is_a_runtime_error():
    """A broker that hangs up without replying raises RuntimeError."""
    # Not tmp_path: macOS caps Unix socket paths at 104 bytes.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "broker.sock"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(path))
            server.listen(1)

            def hang_up():
                """Accept one request and close without replying."""
                connection, _ = server.accept()
                connection.recv(65536)
                connection.close()

            thread = threading.Thread(target=hang_up)
            thread.start()
            with pytest.raises(RuntimeError):
                broker_request(
                    dict(action="ping"), dict(socket=str(path), request_timeout_sec=1)
                )
            thread.join()
