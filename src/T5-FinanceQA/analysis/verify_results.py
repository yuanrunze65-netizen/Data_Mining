"""Verify submitted FinanceQA records offline. Never invokes the answerer or judge."""
import hashlib
import json
from pathlib import Path


TASK = Path(__file__).resolve().parents[1]
RESULTS = TASK / "results"
WORKSPACE = TASK.parents[1] / "DM_2026_Dataset/FinanceQA/FinanceQA/agent_workspace"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(ok, what):
    if not ok:
        raise ValueError(f"Mismatch: {what}")


def check_hash(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    check(digest == expected, path)


def keyed(rows, ids, description):
    index = {row["question_id"]: row for row in rows}
    check(len(index) == len(rows) and index.keys() == ids, description)
    return index


def verify_run(name, frozen):
    folder = RESULTS / name
    cfg = load(folder / "config.json")
    split = name.split("-")[0]
    expected = dict(frozen, variant="basic") if name == "train-basic-v2" else frozen
    check(all(cfg[k] == v for k, v in expected.items()), name + " configuration")
    questions = WORKSPACE / split / "questions.json"
    check_hash(questions, cfg["questions_sha256"])
    ids = {q["question_id"] for q in load(questions)}
    check(cfg["split"] == split and cfg["question_count"] == len(ids), name + " split")
    answers = keyed(load(folder / "predictions.json"), ids, name + " predictions")
    trace = (folder / "trace.jsonl").read_text(encoding="utf-8-sig").splitlines()
    logs = keyed([json.loads(line) for line in trace], ids, name + " logs")
    summary = load(folder / "summary.json")
    calls = sum(len(log["calls"]) for log in logs.values())
    check(calls == summary["tool_calls"], name + " tool calls")
    check(all(answers[q]["answer"].strip() and logs[q]["status"] == "answered"
              for q in ids), name + " answers")

    filename = "evaluation-recovered.json" if name == "train-basic-v2" else "evaluation.json"
    evaluation = load(folder / filename)
    check(evaluation["evaluation_complete"] and evaluation["expected_questions"] == len(ids),
          name + " evaluation")
    scores = keyed(evaluation["results"], ids, name + " scores")
    supported = sum(row["context_quality"] == "CORRECT_INFO" for row in scores.values())
    check(supported == evaluation["correct_info"] and
          abs(100 * supported / len(ids) - evaluation["support_percentage"]) < 1e-6,
          name + " support")
    print(f"{name}: {supported}/{len(ids)} supported, {calls} tool calls")


def main():
    frozen = load(RESULTS / "frozen-v2.json")
    for path, digest in frozen["source_files"].items():
        check_hash(TASK / path, digest)
    check_hash(WORKSPACE / "data/finance.db", frozen["finance_db_sha256"])
    for path, digest in frozen["filings"].items():
        check_hash(WORKSPACE / "data" / path, digest)
    index = load(RESULTS / "index.json")
    check(index["index_sha256"] == frozen["index_sha256"] and
          {f["path"]: f["sha256"] for f in index["filings"]} == frozen["filings"],
          "original index manifest")
    for name in ("train-basic-v2", "train-hybrid-v2", "test-v2"):
        verify_run(name, frozen)


if __name__ == "__main__":
    main()
