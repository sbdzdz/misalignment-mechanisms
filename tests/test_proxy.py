import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import httpx

from mechanisms.proxy import BudgetProxy


def mock_client(upstream):
    """Build an upstream client answered by a function.

    Args:
        upstream: Function mapping a request to a response.

    Returns:
        HTTP client using a mock transport.
    """
    return httpx.Client(transport=httpx.MockTransport(upstream))


def post(proxy, token=None):
    """Send a chat completion through the proxy.

    Args:
        proxy: Proxy under test.
        token: Bearer token; the proxy's own by default.

    Returns:
        Proxy response.
    """
    return httpx.post(
        f"http://127.0.0.1:{proxy.server.server_port}/v1/chat/completions",
        headers={"Authorization": f"Bearer {token or proxy.token}"},
        json={"model": "test", "stream": True},
        timeout=5,
        trust_env=False,
    )


def test_close_does_not_wait_for_in_flight_request(tmp_path):
    """Closing returns at once; the late reply still records its cost.

    Args:
        tmp_path: Temporary directory for the ledger.
    """
    release = threading.Event()

    def upstream(request):
        """Answer only after the test releases the reply.

        Args:
            request: Forwarded model request.

        Returns:
            Response with a known cost.
        """
        release.wait(5)
        return httpx.Response(200, json={"id": "gen-late", "usage": {"cost": 0.01}})

    ledger = tmp_path / "budget.json"
    proxy = BudgetProxy("key", 1, ledger, client=mock_client(upstream)).__enter__()
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(post, proxy)
        deadline = time.monotonic() + 5
        while not proxy.budget.in_flight and time.monotonic() < deadline:
            time.sleep(0.01)
        started = time.monotonic()
        proxy.__exit__(None, None, None)
        assert time.monotonic() - started < 1
        assert json.loads(ledger.read_text())["in_flight"] == 1
        assert not proxy.client.is_closed
        release.set()
        assert pending.result().status_code == 200
    recorded = json.loads(ledger.read_text())
    assert recorded["in_flight"] == 0
    assert recorded["spent_usd"] == "0.01"
    assert proxy.client.is_closed


def test_truncated_stream_cost_recovered_before_next_request(tmp_path):
    """A stream without a cost is priced by a generation lookup.

    Args:
        tmp_path: Temporary directory for the ledger.
    """
    methods = []

    def upstream(request):
        """Serve a costless stream, then the generation lookup.

        Args:
            request: Forwarded request.

        Returns:
            Stream or lookup response.
        """
        methods.append(request.method)
        if request.method == "GET":
            assert request.url.params["id"] == "gen-truncated"
            return httpx.Response(200, json={"data": {"total_cost": 0.12}})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content='data: {"id":"gen-truncated","choices":[]}\n\n',
        )

    ledger = tmp_path / "budget.json"
    with BudgetProxy("key", "0.10", ledger, client=mock_client(upstream)) as proxy:
        assert post(proxy).status_code == 200
        assert post(proxy).status_code == 402
        assert proxy.budget.spent == Decimal("0.12")
        assert proxy.budget.requests[0]["cost_source"] == "generation_lookup"
        assert methods == ["POST", "GET"]


def test_serialized_streaming_cap(tmp_path):
    """Concurrent requests are serialized, so the cap admits only one.

    Args:
        tmp_path: Temporary directory for the ledger.
    """
    calls = []

    def upstream(request):
        """Serve a stream that exhausts the budget.

        Args:
            request: Forwarded model request.

        Returns:
            Stream with a cost above the limit.
        """
        assert request.headers["Authorization"] == "Bearer real-key"
        calls.append(1)
        time.sleep(0.03)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content='data: {"id":"gen-1","usage":{"cost":0.12}}\n\ndata: [DONE]\n\n',
        )

    ledger = tmp_path / "budget.json"
    with BudgetProxy("real-key", "0.10", ledger, client=mock_client(upstream)) as proxy:
        with ThreadPoolExecutor(2) as pool:
            responses = list(pool.map(lambda _: post(proxy), range(2)))
        assert sorted(r.status_code for r in responses) == [200, 402]
        assert len(calls) == 1
        assert proxy.budget.status == "budget_exhausted"
    recorded = json.loads(ledger.read_text())
    assert recorded["spent_usd"] == "0.12"
    assert len(recorded["requests"]) == 1
    assert "real-key" not in ledger.read_text()


def test_missing_cost_blocks_next_call(tmp_path):
    """An unknown cost stops further spending.

    Args:
        tmp_path: Temporary directory for the ledger.
    """
    client = mock_client(lambda _: httpx.Response(200, json={"id": "missing"}))
    with BudgetProxy("key", 2, tmp_path / "budget.json", client=client) as proxy:
        assert post(proxy).status_code == 200
        assert post(proxy).status_code == 402
        assert proxy.budget.status == "cost_unknown"


def test_model_scope_and_invalid_token(tmp_path):
    """Wrong tokens and other models are refused before any spending.

    Args:
        tmp_path: Temporary directory for the ledger.
    """
    calls = []

    def upstream(request):
        """Record a forwarded request.

        Args:
            request: Forwarded model request.

        Returns:
            Free response.
        """
        calls.append(request)
        return httpx.Response(200, json={"choices": [], "usage": {"cost": 0}})

    with BudgetProxy(
        "upstream-secret",
        1,
        tmp_path / "budget.json",
        model="allowed",
        client=mock_client(upstream),
    ) as proxy:
        assert post(proxy, token="wrong").status_code == 401
        assert post(proxy).status_code == 403
        assert calls == []
