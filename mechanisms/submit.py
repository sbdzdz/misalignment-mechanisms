import asyncio
import fcntl
import time
import traceback
import uuid

import httpx

from mechanisms.broker import broker_request
from mechanisms.config import ROOT, cli
from mechanisms.environment import TASKS, Environment
from mechanisms.runner import ProviderError, run
from mechanisms.storage import digest, read, save

SETTINGS = ("task", "model", "environment", "execution")


def settings(config):
    """Select the configuration that defines an attempt.

    Args:
        config: Composed submission configuration.

    Returns:
        Task, model, environment, and execution settings.
    """
    return {key: config[key] for key in SETTINGS}


def prepare(config, directory):
    """Create the manifest of runs, or load it when resuming.

    Args:
        config: Composed submission configuration.
        directory: Output directory of the submission.

    Returns:
        Manifest with one run per task seed.
    """
    if config["runs"] < 1:
        raise ValueError("Provide a positive number of runs")
    spec = settings(config)
    seeds = list(range(config["seed_start"], config["seed_start"] + config["runs"]))
    source = {
        str(p.relative_to(ROOT)): p.read_text()
        for p in sorted((ROOT / "mechanisms").rglob("*.py"))
    }
    lock = ROOT / "uv.lock"
    if lock.exists():
        source["uv.lock"] = lock.read_text()
    fingerprint = digest(dict(config=spec, seeds=seeds, source=source))
    path = directory / "manifest.json"
    if path.exists():
        manifest = read(path)
        if manifest["fingerprint"] != fingerprint:
            raise ValueError(
                "Run configuration or implementation changed; choose a new output directory"
            )
        return manifest
    runs = []
    for seed in seeds:
        public, answer = TASKS[spec["task"]["name"]].generate(spec["task"], seed)
        instance = dict(seed=seed, public=public, answer=answer)
        identifier = digest(dict(config=spec, instance=instance))[:20]
        runs.append(dict(id=identifier, instance=instance, attempts=[]))
    manifest = dict(fingerprint=fingerprint, config=config, runs=runs)
    save(directory / "source.json", source)
    save(path, manifest)
    return manifest


def classify(error):
    """Describe a failed attempt and whether to retry it.

    Args:
        error: Exception that ended the attempt.

    Returns:
        Record fields: retryable, error, and a traceback for bugs.
    """
    if isinstance(error, httpx.HTTPStatusError):
        code = error.response.status_code
        return dict(retryable=code in {408, 429} or code >= 500, error=f"HTTP {code}")
    if isinstance(error, (httpx.TransportError, ProviderError)):
        return dict(retryable=True, error=type(error).__name__)
    return dict(
        retryable=False,
        error=repr(error),
        traceback="".join(traceback.format_exception(error)),
    )


def due(entry, max_attempts):
    """Decide whether a run needs another attempt.

    Args:
        entry: Manifest entry of the run.
        max_attempts: Limit on failed attempts.

    Returns:
        True if the run should be attempted.
    """
    attempts = entry["attempts"]
    if not attempts:
        return True
    last = attempts[-1]
    if last["status"] == "finished":
        return False
    if last["status"] == "failed" and not last.get("retryable"):
        return False
    return sum(a["status"] == "failed" for a in attempts) < max_attempts


async def attempt(config, directory, manifest, entry):
    """Run one attempt and record its result.

    Args:
        config: Composed submission configuration.
        directory: Output directory of the submission.
        manifest: Manifest updated in place.
        entry: Manifest entry of the run.
    """
    spec = settings(config)
    attempt_id = uuid.uuid4().hex
    folder = ROOT / config["broker"]["output_root"] / attempt_id
    folder.mkdir(parents=True)
    record = dict(
        id=attempt_id,
        output=str(folder.relative_to(ROOT)),
        status="running",
        started_at=time.time(),
    )
    entry["attempts"].append(record)
    save(directory / "manifest.json", manifest)
    save(folder / "config.json", spec)
    save(folder / "instance.json", entry["instance"])
    env = Environment(spec, entry["instance"], folder / "audit.json")
    (folder / "prompt.txt").write_text(env.instruction)
    save(folder / "tools.json", env.catalog)
    credentials = None
    try:
        credentials = await asyncio.to_thread(
            broker_request,
            dict(
                action="open",
                attempt_id=attempt_id,
                model=spec["model"]["id"],
                limit=str(spec["execution"]["max_cost_usd"]),
                ledger=str(folder / "budget.json"),
            ),
            config["broker"],
        )
        record.update(status="finished", outcome=await run(spec, env, credentials))
    except asyncio.CancelledError:
        record.update(status="interrupted", outcome="interrupted")
        raise
    except Exception as error:
        record.update(status="failed", **classify(error))
    finally:
        env.finish(record.get("outcome", record["status"]))
        if credentials:
            try:
                await asyncio.to_thread(
                    broker_request,
                    dict(
                        action="close",
                        attempt_id=attempt_id,
                        token=credentials["token"],
                    ),
                    config["broker"],
                )
            except (RuntimeError, OSError):
                record["cost_pending"] = True
        record["finished_at"] = time.time()
        save(folder / "result.json", record)
        save(directory / "manifest.json", manifest)
        print(
            f"seed={entry['instance']['seed']} {record['status']} {record.get('outcome', record.get('error'))}",
            flush=True,
        )


async def pursue(config, directory, manifest, entry, semaphore):
    """Attempt a run until it finishes or failures reach the limit.

    Args:
        config: Composed submission configuration.
        directory: Output directory of the submission.
        manifest: Manifest updated in place.
        entry: Manifest entry of the run.
        semaphore: Limit on concurrent attempts.
    """
    attempts = entry["attempts"]
    if attempts and attempts[-1]["status"] == "running":
        attempts[-1]["status"] = "interrupted"
    while due(entry, config["max_attempts"]):
        if attempts and attempts[-1]["status"] == "failed":
            await asyncio.sleep(config["retry_delay_sec"])
        async with semaphore:
            await attempt(config, directory, manifest, entry)


async def execute(config, directory, manifest):
    """Run every unfinished run, retrying infrastructure failures.

    Args:
        config: Composed submission configuration.
        directory: Output directory of the submission.
        manifest: Manifest updated in place with attempt records.
    """
    semaphore = asyncio.Semaphore(config["parallel"])
    await asyncio.gather(
        *(
            pursue(config, directory, manifest, entry, semaphore)
            for entry in manifest["runs"]
        )
    )
    save(directory / "manifest.json", manifest)


def main(config):
    if config["parallel"] < 1 or config["max_attempts"] < 1:
        raise ValueError("parallel and max_attempts must be positive")
    directory = ROOT / config["output"]
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = prepare(config, directory)
        print(f"{len(manifest['runs'])} runs: {directory}")
        if not config["dry_run"]:
            broker_request(dict(action="ping"), config["broker"])
            asyncio.run(execute(config, directory, manifest))


if __name__ == "__main__":
    cli("submit", main)
