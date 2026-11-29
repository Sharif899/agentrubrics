"""CLI end to end: init, run, leaderboard, and blind review."""

import json

from agentrubrics.agents import LocalMathAgent
from agentrubrics.cli import main
from agentrubrics.datasets import EvalDataset, EvalTask
from agentrubrics.rubrics import load_rubric
from agentrubrics.runner import RunResult, run_eval


def test_init_writes_loadable_files(tmp_path):
    target = tmp_path / "quickstart"
    assert main(["init", str(target)]) == 0
    rubric = load_rubric(str(target / "rubric.yaml"))
    assert rubric.name == "quickstart-math"
    assert (target / "dataset.jsonl").read_text(encoding="utf-8").count("\n") == 6


def test_run_end_to_end(tmp_path, capsys):
    target = tmp_path / "quickstart"
    assert main(["init", str(target)]) == 0
    out = tmp_path / "run.json"
    code = main(
        [
            "run",
            "--dataset", str(target / "dataset.jsonl"),
            "--rubric", str(target / "rubric.yaml"),
            "--agent", "local-math",
            "--out", str(out),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "overall 1.000" in captured.out
    assert "pass rate 100.0%" in captured.out
    saved = RunResult.load(str(out))
    assert saved.n == 6
    assert saved.overall_mean == 1.0


def test_chat_agent_without_key_fails_cleanly(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("AGENTRUBRICS_API_KEY", raising=False)
    target = tmp_path / "quickstart"
    main(["init", str(target)])
    code = main(
        [
            "run",
            "--dataset", str(target / "dataset.jsonl"),
            "--rubric", str(target / "rubric.yaml"),
            "--agent", "chat",
            "--out", str(tmp_path / "run.json"),
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "AGENTRUBRICS_API_KEY" in captured.err


def test_missing_dataset_file_fails_cleanly(tmp_path, capsys):
    code = main(
        [
            "run",
            "--dataset", str(tmp_path / "missing.jsonl"),
            "--rubric", str(tmp_path / "missing.yaml"),
            "--out", str(tmp_path / "run.json"),
        ]
    )
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_leaderboard_from_two_runs(tmp_path, capsys, examples_dir):
    from agentrubrics.datasets import load_dataset

    dataset = load_dataset(str(examples_dir / "quickstart_dataset.jsonl"))
    rubric = load_rubric(str(examples_dir / "quickstart_rubric.yaml"))
    good = run_eval(dataset, rubric, LocalMathAgent())
    wrong = EvalDataset(
        name=dataset.name,
        version=dataset.version,
        tasks=[EvalTask(id="w1", prompt="What is 1 + 1?", reference="3")],
    )
    bad = run_eval(wrong, rubric, LocalMathAgent())
    good_path = tmp_path / "good.json"
    bad_path = tmp_path / "bad.json"
    json_out = tmp_path / "board.json"
    good.save(str(good_path))
    bad.save(str(bad_path))
    code = main(
        [
            "leaderboard",
            str(good_path),
            str(bad_path),
            "--json-out",
            str(json_out),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "# Leaderboard: quickstart_dataset / quickstart-math" in out
    assert "| local-math | local-math | 1.000 | 100.0% | 6 |" in out
    assert json.loads(json_out.read_text(encoding="utf-8"))["rows"][0]["overall"] == 1.0


def test_review_flow_through_cli(tmp_path, capsys, examples_dir):
    from agentrubrics.datasets import load_dataset

    dataset = load_dataset(str(examples_dir / "quickstart_dataset.jsonl"))
    rubric = load_rubric(str(examples_dir / "quickstart_rubric.yaml"))
    run = run_eval(dataset, rubric, LocalMathAgent())
    run_path = tmp_path / "run.json"
    queue_path = tmp_path / "queue.json"
    run.save(str(run_path))

    assert (
        main(["review", "add", "--queue", str(queue_path), "--run", str(run_path)]) == 0
    )
    assert main(["review", "list", "--queue", str(queue_path)]) == 0
    listed = capsys.readouterr().out
    assert "R-001" in listed
    assert "correctness=0-4" in listed

    scores = json.dumps({"correctness": 4, "format": 4})
    assert (
        main(
            [
                "review", "submit",
                "--queue", str(queue_path),
                "--item", "R-001",
                "--reviewer", "ada",
                "--scores", scores,
            ]
        )
        == 0
    )
    assert "Status: open" in capsys.readouterr().out
    assert (
        main(
            [
                "review", "submit",
                "--queue", str(queue_path),
                "--item", "R-001",
                "--reviewer", "grace",
                "--scores", json.dumps({"correctness": 1, "format": 4}),
            ]
        )
        == 0
    )
    assert "Status: needs_adjudication" in capsys.readouterr().out
    assert (
        main(
            [
                "review", "adjudicate",
                "--queue", str(queue_path),
                "--item", "R-001",
                "--adjudicator", "linus",
                "--scores", json.dumps({"correctness": 3, "format": 4}),
            ]
        )
        == 0
    )
    assert "Status: adjudicated" in capsys.readouterr().out


def test_review_submit_with_bad_json_fails_cleanly(tmp_path, capsys):
    queue_path = tmp_path / "queue.json"
    code = main(
        [
            "review", "submit",
            "--queue", str(queue_path),
            "--item", "R-001",
            "--reviewer", "ada",
            "--scores", "{not json",
        ]
    )
    assert code == 1
    assert "not valid JSON" in capsys.readouterr().err
