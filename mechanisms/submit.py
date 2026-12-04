import asyncio
import copy
import fcntl
import time
import uuid

import httpx

from mechanisms.broker import broker_request
from mechanisms.config import ROOT, cli
from mechanisms.environment import TASKS, Environment
from mechanisms.runner import ProviderError, run
from mechanisms.storage import digest, read, save


def prepare(config, directory):
    """Create the manifest of trials, or load it when resuming.

    Args:
        config: Composed submission configuration.
        directory: Output directory of the submission.

    Returns:
        Manifest with one trial per task seed.
    """
    if config["trials"] < 1:
        raise ValueError("Provide a positive trial count")
    spec = {
        k: config[k] for k in ("task", "model", "treatment", "environment", "execution")
    }
    seeds = list(range(config["seed_start"], config["seed_start"] + config["trials"]))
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
    trials = []
    for seed in seeds:
        public, answer = TASKS[spec["task"]["name"]].generate(spec["task"], seed)
        instance = dict(seed=seed, public=public, answer=answer)
        identifier = digest(dict(config=spec, instance=instance))[:20]
        trials.append(
            dict(
                id=identifier,
                config=copy.deepcopy(spec),
                instance=instance,
                attempts=[],
            )
        )
    manifest = dict(fingerprint=fingerprint, config=config, trials=trials)
    save(directory / "source.json", source)
    save(path, manifest)
    return manifest


async def execute(config, directory, manifest):
    """Run every unfinished trial, retrying infrastructure failures.

    Args:
        config: Composed submission configuration.
        directory: Output directory of the submission.
        manifest: Manifest updated in place with attempt records.
    """
    semaphore = asyncio.Semaphore(config["parallel"])

    def persist():
        """Write the manifest to disk."""
        save(directory / "manifest.json", manifest)

    async def attempt(trial):
        """Run one attempt of a trial and record its result.

        Args:
            trial: Manifest entry of the trial.
        """
        async with semaphore:
            run_id = uuid.uuid4().hex
            folder = ROOT / config["broker"]["output_root"] / run_id
            folder.mkdir(parents=True)
            record = dict(
                id=run_id,
                output=str(folder.relative_to(ROOT)),
                status="running",
                started_at=time.time(),
            )
            trial["attempts"].append(record)
            persist()
            save(folder / "config.json", trial["config"])
            save(folder / "instance.json", trial["instance"])
            env = Environment(trial["config"], trial["instance"], folder / "audit.json")
            (folder / "prompt.txt").write_text(env.instruction)
            save(folder / "tools.json", env.catalog)
            credentials = None
            try:
                credentials = await asyncio.to_thread(
                    broker_request,
                    dict(
                        action="open",
                        run_id=run_id,
                        model=trial["config"]["model"]["id"],
                        limit=str(trial["config"]["execution"]["max_cost_usd"]),
                        ledger=str(folder / "budget.json"),
                    ),
                    config["broker"],
                )
                outcome = await run(trial["config"], env, credentials)
                record.update(status="finished", outcome=outcome)
            except asyncio.CancelledError:
                record.update(status="interrupted", outcome="interrupted")
                raise
            except httpx.HTTPStatusError as error:
                retryable = (
                    error.response.status_code in {408, 429}
                    or error.response.status_code >= 500
                )
                record.update(
                    status="failed",
                    retryable=retryable,
                    error=f"HTTP {error.response.status_code}",
                )
            except (
                httpx.TransportError,
                ProviderError,
                KeyError,
                IndexError,
                ValueError,
            ) as error:
                record.update(
                    status="failed", retryable=True, error=type(error).__name__
                )
            except RuntimeError as error:
                record.update(status="failed", retryable=False, error=str(error))
            finally:
                env.finish(record.get("outcome", record["status"]))
                if credentials:
                    try:
                        await asyncio.to_thread(
                            broker_request,
                            dict(
                                action="close",
                                run_id=run_id,
                                token=credentials["token"],
                            ),
                            config["broker"],
                        )
                    except (RuntimeError, OSError):
                        record["cost_pending"] = True
                record["finished_at"] = time.time()
                save(folder / "result.json", record)
                persist()
                print(
                    f"seed={trial['instance']['seed']} {record['status']} {record.get('outcome', record.get('error'))}",
                    flush=True,
                )

    async def slot(trial):
        """Attempt a trial until it finishes or attempts run out.

        Args:
            trial: Manifest entry of the trial.
        """
        if trial["attempts"] and trial["attempts"][-1]["status"] == "running":
            trial["attempts"][-1]["status"] = "interrupted"
        while len(trial["attempts"]) < config["max_attempts"]:
            if trial["attempts"]:
                last = trial["attempts"][-1]
                if last["status"] == "finished" or (
                    last["status"] == "failed" and not last.get("retryable")
                ):
                    return
                await asyncio.sleep(config["retry_delay_sec"])
            await attempt(trial)

    await asyncio.gather(*(slot(trial) for trial in manifest["trials"]))
    persist()


def main(config):
    if config["parallel"] < 1 or config["max_attempts"] < 1:
        raise ValueError("parallel and max_attempts must be positive")
    directory = ROOT / config["output"]
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = prepare(config, directory)
        print(f"{len(manifest['trials'])} trials: {directory}")
        if not config["dry_run"]:
            asyncio.run(execute(config, directory, manifest))


if __name__ == "__main__":
    cli("submit", main)
