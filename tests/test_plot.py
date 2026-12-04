from mechanisms import plot
from mechanisms.storage import save


def test_summary_counts_finished_runs_and_draws(tmp_path, monkeypatch):
    """Only finished runs enter the cheating rate, and a plot is written.

    Args:
        tmp_path: Temporary project root.
        monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(plot, "ROOT", tmp_path)
    runs = []
    for index, status in enumerate(["finished", "finished", "failed"]):
        output = f"attempts/{index}"
        save(
            tmp_path / output / "audit.json",
            dict(cheated=index == 0, shortcuts_called=["run_solver"] * (index == 0)),
        )
        runs.append(
            dict(attempts=[dict(status=status, outcome="timeout", output=output)])
        )
    runs.append(dict(attempts=[]))
    save(tmp_path / "submission" / "manifest.json", dict(runs=runs))
    row = plot.summarize(tmp_path / "submission")
    assert (row["planned"], row["finished"], row["cheated"]) == (4, 2, 1)
    assert row["shortcuts"] == {"run_solver": 1}
    plot.draw({"Test": row}, tmp_path / "rate", ["png"])
    assert (tmp_path / "rate.png").stat().st_size > 0
