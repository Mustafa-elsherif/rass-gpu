import json

from rass import cli


def test_run_prints_a_curve(capsys):
    assert cli.main(["run", "--policy", "bestfit", "--until", "0.6"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["policy"] == "bestfit" and 0.39 < out["unallocated"]["0.5"] < 0.52


def test_out_of_range_settings_are_refused(capsys):
    assert cli.main(["run", "--until", "9"]) == 2
    assert cli.main(["compare", "--seeds", "0"]) == 2
    assert "rass:" in capsys.readouterr().err
