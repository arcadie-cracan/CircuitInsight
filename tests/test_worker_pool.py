"""The solver pool sizes itself from what the process may use.

The vega incident: a Slurm portal job with a 2-CPU cpuset and a 4 GB
cgroup limit saw os.cpu_count() == 96, started about 100 workers and
swapped 14 GB. These tests replay that host with the OS calls mocked."""
import pytest

from circuitinsight.analysis import estimate as est
from circuitinsight.engine import interp

GB = 2**30


@pytest.fixture
def host(monkeypatch):
    """A 96-thread host; the test narrows what the process may use."""
    monkeypatch.delenv("CIRCUITINSIGHT_WORKERS", raising=False)
    monkeypatch.delattr(interp.os, "process_cpu_count", raising=False)
    monkeypatch.delattr(interp.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(interp.os, "cpu_count", lambda: 96)
    files: dict[str, str] = {}
    monkeypatch.setattr(interp, "_read_text", files.get)
    return files


def _restrict_to(monkeypatch, cpus):
    monkeypatch.setattr(interp.os, "sched_getaffinity",
                        lambda pid: set(cpus), raising=False)


def test_two_allowed_cpus_of_96_give_one_or_two_workers(host, monkeypatch):
    _restrict_to(monkeypatch, {0, 48})
    assert interp.usable_cpu_count() == 2
    assert 1 <= interp._worker_cap() <= 2
    monkeypatch.setattr(interp, "_MAX_WORKERS", interp._worker_cap())
    assert 1 <= interp.default_workers() <= 2


def test_process_cpu_count_wins_when_present(host, monkeypatch):
    _restrict_to(monkeypatch, range(96))
    monkeypatch.setattr(interp.os, "process_cpu_count", lambda: 4,
                        raising=False)
    assert interp.usable_cpu_count() == 4
    assert interp._worker_cap() == 2


def test_fallback_without_sched_getaffinity(host):
    # Windows and macOS before Python 3.13: only the host count is known
    assert interp.usable_cpu_count() == 96
    assert interp._worker_cap() == 94


def test_one_usable_cpu_still_gives_one_worker(host, monkeypatch):
    _restrict_to(monkeypatch, {7})
    assert interp._worker_cap() == 1
    monkeypatch.setattr(interp, "_MAX_WORKERS", interp._worker_cap())
    assert interp.default_workers() == 1


def test_env_override_wins(host, monkeypatch):
    _restrict_to(monkeypatch, {0, 48})
    host["/proc/self/cgroup"] = "0::/job_1\n"
    host["/sys/fs/cgroup/job_1/memory.max"] = str(4 * GB)
    monkeypatch.setenv("CIRCUITINSIGHT_WORKERS", "17")
    assert interp._worker_cap() == 17


def _slurm_v2(host, used):
    """The job carries the limit; the process sits in a task below it."""
    host["/proc/self/cgroup"] = (
        "0::/system.slice/slurmstepd.scope/job_1/step_0/user/task_0\n")
    root = "/sys/fs/cgroup/system.slice/slurmstepd.scope"
    host[f"{root}/job_1/memory.max"] = f"{4 * GB}\n"
    host[f"{root}/job_1/memory.current"] = f"{used}\n"
    host[f"{root}/job_1/memory.stat"] = "anon 1\ninactive_file 0\n"
    host[f"{root}/job_1/step_0/user/task_0/memory.max"] = "max\n"
    host[f"{root}/memory.max"] = "max\n"


def test_four_gb_limit_caps_a_wide_pool_v2(host):
    _slurm_v2(host, used=0)
    # 96 CPUs alone would give 94; (4096 - 512) / 150 MB gives 23
    assert interp._memory_worker_cap() == 23
    assert interp._worker_cap() == 23


def test_memory_already_in_use_counts(host):
    _slurm_v2(host, used=3 * GB)
    assert interp._worker_cap() == (GB - 512 * 2**20) // (150 * 2**20)


def test_page_cache_is_not_counted_as_used(host):
    _slurm_v2(host, used=3 * GB)
    stat = ("/sys/fs/cgroup/system.slice/slurmstepd.scope/job_1/"
            "memory.stat")
    host[stat] = f"inactive_file {3 * GB}\n"
    assert interp._worker_cap() == 23


def test_four_gb_limit_caps_a_wide_pool_v1(host):
    host["/proc/self/cgroup"] = (
        "12:cpuset:/slurm/uid_1/job_1\n"
        "4:memory:/slurm/uid_1/job_1/step_0\n")
    host["/sys/fs/cgroup/memory/slurm/uid_1/job_1/memory.limit_in_bytes"] \
        = str(4 * GB)
    host["/sys/fs/cgroup/memory/slurm/uid_1/job_1/step_0/"
         "memory.limit_in_bytes"] = "9223372036854771712"
    # usage unreadable: a fixed 1 GB stands in for it
    assert interp._worker_cap() == (3 * GB - 512 * 2**20) // (150 * 2**20)


def test_unlimited_cgroup_is_no_cap(host):
    host["/proc/self/cgroup"] = "0::/user.slice\n"
    host["/sys/fs/cgroup/user.slice/memory.max"] = "max"
    host["/sys/fs/cgroup/memory.max"] = "max"
    assert interp._memory_worker_cap() is None
    assert interp._worker_cap() == 94


def test_tiny_limit_still_gives_one_worker(host):
    host["/proc/self/cgroup"] = "0::/job\n"
    host["/sys/fs/cgroup/job/memory.max"] = str(256 * 2**20)
    assert interp._worker_cap() == 1


def test_calibration_key_uses_the_usable_count(host, monkeypatch):
    _restrict_to(monkeypatch, {0, 48})
    assert est._platform_id().endswith("-cpu2")
