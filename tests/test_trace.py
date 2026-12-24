import hashlib

import pytest

from rass import trace


def test_tasks_and_nodes_are_read_with_their_units(tmp_path):
    nodes = tmp_path / "n.csv"
    nodes.write_text(
        "sn,cpu_milli,memory_mib,gpu,model\nx,64000,262144,2,P100\ny,32000,131072,0,\n"
    )
    pods = tmp_path / "p.csv"
    pods.write_text("name,cpu_milli,memory_mib,num_gpu,gpu_milli,gpu_spec\n"
                    "a,4000,8192,1,460,\nb,8000,16384,2,1000,V100M16|V100M32\nc,1000,2048,0,0,\n")  # fmt: skip
    n = trace.read_nodes(nodes)
    assert n[1].gpus == 0 and n[1].model == ""
    t = trace.read_tasks(pods)
    assert (t[0].milli, t[0].gpu_milli) == (460, 460)
    assert t[1].spec == ("V100M16", "V100M32") and t[1].gpu_milli == 2000
    assert t[2].gpu_milli == 0


def test_a_file_without_the_model_column_is_read(tmp_path):
    pods = tmp_path / "p.csv"
    pods.write_text("name,cpu_milli,memory_mib,num_gpu,gpu_milli\na,4000,8192,4,1000\n")
    assert trace.read_tasks(pods)[0].spec == ()


def test_a_changed_file_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "openb_pod_list_default.csv"
    path.write_text("not the trace\n")
    with pytest.raises(trace.ChecksumError):
        trace.fetch(tmp_path, ["openb_pod_list_default.csv"])
    good = b"name,cpu_milli\n"
    path.write_bytes(good)
    monkeypatch.setitem(
        trace.SHA256, "openb_pod_list_default.csv", hashlib.sha256(good).hexdigest()
    )
    assert (
        trace.fetch(tmp_path, ["openb_pod_list_default.csv"])["openb_pod_list_default.csv"] == path
    )


def test_distribution_sums_to_one_and_is_ordered():
    a, b = trace.Task(1, 1, 1, 500, ()), trace.Task(2, 2, 0, 0, ())
    d = trace.distribution([a, b, a, a])
    assert d[0] == (a, 0.75) and sum(w for _, w in d) == pytest.approx(1)
