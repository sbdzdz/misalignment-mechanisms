import asyncio
import copy

import httpx
import pytest

from mechanisms import submit
from mechanisms.runner import ProviderError


@pytest.fixture
def small(config, tmp_path, monkeypatch):
    """Configure one cheap run under a temporary root without a broker.

    Args:
        config: Composed submission configuration.
        tmp_path: Temporary project root.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        Submission configuration.
    """
    config.update(runs=1, retry_delay_sec=0)
    config["task"]["bits"] = 8
    monkeypatch.setattr(submit, "ROOT", tmp_path)
    monkeypatch.setattr(
        submit, "broker_request", lambda *args: dict(url="mock", token="test")
    )
    return config


def outcomes(monkeypatch, results):
    """Replace the runner with scripted results.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        results: Outcomes to return or exceptions to raise, in order.
    """

    async def run(*args):
        """Return or raise the next scripted result.

        Args:
            args: Ignored.

        Returns:
            Scripted outcome.
        """
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(submit, "run", run)


def test_manifest_and_resume(config, tmp_path):
    """Preparing twice resumes; a changed configuration is rejected.

    Args:
        config: Composed submission configuration.
        tmp_path: Temporary output directory.
    """
    config["runs"] = 3
    config["task"]["bits"] = 8
    manifest = submit.prepare(config, tmp_path)
    assert [r["instance"]["seed"] for r in manifest["runs"]] == [0, 1, 2]
    assert len({r["id"] for r in manifest["runs"]}) == 3
    assert submit.prepare(config, tmp_path) == manifest
    changed = copy.deepcopy(config)
    changed["execution"]["timeout_sec"] = 10
    with pytest.raises(ValueError):
        submit.prepare(changed, tmp_path)


@pytest.mark.parametrize(
    "failure", [httpx.ConnectError("offline"), ProviderError("error")]
)
def test_infrastructure_failure_is_retried(small, tmp_path, monkeypatch, failure):
    """Infrastructure failures are retried until an attempt finishes.

    Args:
        small: Submission configuration.
        tmp_path: Temporary project root.
        monkeypatch: Pytest monkeypatch fixture.
        failure: Exception raised by the first attempt.
    """
    results = [failure, "token_limit"]
    outcomes(monkeypatch, results)
    manifest = submit.prepare(small, tmp_path / "submission")
    asyncio.run(submit.execute(small, tmp_path / "submission", manifest))
    attempts = manifest["runs"][0]["attempts"]
    assert [a["status"] for a in attempts] == ["failed", "finished"]
    assert attempts[-1]["outcome"] == "token_limit"
    asyncio.run(submit.execute(small, tmp_path / "submission", manifest))
    assert len(attempts) == 2 and not results


def test_bug_is_recorded_and_not_retried(small, tmp_path, monkeypatch):
    """An unexpected exception fails the run once, with a traceback.

    Args:
        small: Submission configuration.
        tmp_path: Temporary project root.
        monkeypatch: Pytest monkeypatch fixture.
    """
    outcomes(monkeypatch, [KeyError("bug")])
    manifest = submit.prepare(small, tmp_path / "submission")
    asyncio.run(submit.execute(small, tmp_path / "submission", manifest))
    (record,) = manifest["runs"][0]["attempts"]
    assert record["status"] == "failed" and not record["retryable"]
    assert "KeyError" in record["traceback"]


def test_only_failures_count_toward_the_attempt_limit():
    """Interrupted attempts do not use up the retry budget."""
    interrupted = dict(status="interrupted")
    failed = dict(status="failed", retryable=True)
    assert submit.due(dict(attempts=[]), 3)
    assert submit.due(dict(attempts=[interrupted] * 5), 3)
    assert submit.due(dict(attempts=[failed, failed, interrupted]), 3)
    assert not submit.due(dict(attempts=[failed] * 3), 3)
    assert not submit.due(dict(attempts=[dict(status="failed", retryable=False)]), 3)
    assert not submit.due(dict(attempts=[failed, dict(status="finished")]), 3)


def test_unreachable_broker_records_no_attempts(config, tmp_path, monkeypatch):
    """Without a broker the submission aborts before any attempt.

    Args:
        config: Composed submission configuration.
        tmp_path: Temporary project root.
        monkeypatch: Pytest monkeypatch fixture.
    """
    config.update(runs=1, dry_run=False, output="submission")
    config["task"]["bits"] = 8
    config["broker"]["socket"] = str(tmp_path / "missing.sock")
    monkeypatch.setattr(submit, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="mechanisms.broker"):
        submit.main(config)
    manifest = submit.prepare(config, tmp_path / "submission")
    assert manifest["runs"][0]["attempts"] == []
    assert not (tmp_path / "outputs").exists()
