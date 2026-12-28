import csv

from src.evaluate import main


def test_baseline_csv(tmp_path):
    output = tmp_path / "results" / "test.csv"
    main(["--episodes", "1", "--max-steps", "3", "--output", str(output)])
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 4
    assert {(row["agent"], row["attacker"]) for row in rows} == {
        (agent, attacker)
        for agent in ("random", "rule")
        for attacker in ("b_line", "meander")
    }
    for row in rows:
        assert int(row["decisions"]) == 3
        assert float(row["defense_success_rate"]) in (0, 1)
        assert 0 <= float(row["decision_latency_median_ms"]) <= float(row["decision_latency_p95_ms"])
