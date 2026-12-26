"""go2_queue.sh and go2_queue_jobs.sh on a stand-in machine: made-up jobs, GPU, T37 folder, sisters and twin. No GPU, no real launcher, no real job name on a command line."""
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import time

import pytest

MB = Path(__file__).resolve().parents[2]
REL = "scripts/reinforcement_learning/model_based"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
TRAIN = "made_up_tr.py"                                                        # stands for the policy trainer: guards on this laptop look for the real name


def git(d, *a):
    return subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()


class Machine:
    def __init__(self, d, lines=None):
        self.d, self.ws, self.started = d, d / "ws", []
        self.code = self.ws / "wt/ws-queue"
        mb = self.code / REL
        mb.mkdir(parents=True)
        (self.code / ".gitignore").write_text("logs/\n")
        (mb / "go2_queue.sh").write_text((MB / "go2_queue.sh").read_text().replace("e1_train.py", TRAIN))
        self.job = mb / "job.sh"
        self.job.write_text('echo "$QUEUE_JOB" >> $D/calls\neval "$*"\n')
        self.rel = f"wt/ws-queue/{REL}/job.sh"
        (mb / "go2_queue_list.txt").write_text("# made up\n" + "".join(self.line(*x) for x in lines or [("a", "-", "true"), ("b", "a", "true")]))
        for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"]):
            git(self.code, *c)
        self.commit = git(self.code, "rev-parse", "HEAD")
        self.q, self.script = self.code / "logs/p2/queue", mb / "go2_queue.sh"
        (d / "bin").mkdir()
        (d / "bin/nvidia-smi").write_text(f"#!/bin/bash\ncat {d}/free\n")
        # only processes of this stand-in: a real job on this computer must not count here
        (d / "bin/pgrep").write_text(f'#!/bin/bash\n/usr/bin/pgrep "$@" | while read p; do [[ $(readlink /proc/$p/cwd) != {d}/* ]] || echo $p; done\n')
        for f in (d / "bin").iterdir():
            f.chmod(0o755)
        self.free(20000)
        t37 = self.ws / "wt/t37/logs/p2/t37_replication_1224_0827/train"
        t37.mkdir(parents=True)
        for k in range(12):
            (t37 / f"{k}.json").write_text("{}")

    free = lambda self, v: (self.d / "free").write_text(f"{v}\n")
    line = lambda self, name, needs, arg, minutes=5, mib=100, s=None: f"{name} | {needs} | {mib} | {minutes} | {s or sha(self.job)[:12]} | {self.rel} | {arg}\n"
    env = lambda self, **k: {**os.environ, "PATH": f"{self.d}/bin:{os.environ['PATH']}", "WS": str(self.ws), "EXPECT": self.commit, "D": str(self.d), "TICK": "0.2", "WAIT": "0.2",
                             "END": str(int(time.time()) + 86400), **k}

    def __call__(self, *a, **k):
        r = subprocess.run(["bash", str(self.script), *map(str, a)], env=self.env(**k), capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def start(self, text="stand-in text", **k):
        self.p = subprocess.Popen(["bash", str(self.script), "run", text], env=self.env(**k), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        self.started.append(self.p)
        return self

    def until(self, ok, t=20):
        end = time.time() + t
        while not ok():
            assert time.time() < end, self.report()
            time.sleep(0.05)

    def stop(self):
        self.p.send_signal(signal.SIGTERM)                                     # the queue ends its own job, too
        assert self.p.wait(20) == 3, self.report()

    now = lambda self: (self.q / "now").read_text() if (self.q / "now").exists() else ""
    report = lambda self: (self.q / "report.txt").read_text() if (self.q / "report.txt").exists() else ""
    calls = lambda self: (self.d / "calls").read_text().split() if (self.d / "calls").exists() else []
    there = lambda self, kind: sorted(p.name for p in (self.q / kind).iterdir()) if (self.q / kind).exists() else []

    def process(self, name, where):
        where.mkdir(parents=True, exist_ok=True)
        self.started.append(subprocess.Popen(["bash", "-c", 'exec -a "$0" sleep 60', name], cwd=where))
        return self.started[-1]


@pytest.fixture
def make(tmp_path):
    got = []

    def f(*a):
        got.append(Machine(tmp_path, *a))
        return got[-1]
    yield f
    for p in (p for m in got for p in m.started if p.poll() is None):          # only what this test started itself
        p.terminate()
        p.wait(20)


def test_refusals(make):
    m = make()
    for a, k, why in ((("run",), {}, "no approval text"), (("run", " "), {}, "no approval text"), (("run", "I approve <..>"), {}, "no approval text"),
                      (("run", "yes for go2_sisters.sh"), {}, "names a project script"), (("run", "ok"), dict(EXPECT="0" * 12), "not a clean"), (("run", "ok"), dict(EXPECT=""), "set EXPECT"),
                      (("x", "ok"), {}, "mode 'x'"), (("add", "ok", "/nowhere"), {}, "never started")):
        rc, out = m(*a, **k)
        assert rc == 2 and why in out, out
    m.job.write_text("changed")
    rc, out = m("run", "ok")
    assert rc == 2 and "not a clean" in out and m.calls() == [] and "never started" in m("status")[1]


@pytest.mark.parametrize("bad,why", [(("a", "x", "true"), "needs x"), (("a", "b", "true"), "needs b"), (("a", "-", "true", 5, 100, "0" * 12), "is not 000000000000"),
                                     (("a b", "-", "true"), "not a line"), (("b", "-", "true"), "is there already")])
def test_a_bad_list_starts_nothing(make, bad, why):
    m = make([bad, ("b", "-", "true")])
    rc, out = m("run", "ok")
    assert rc == 2 and why in out and not (m.q / "list.txt").exists(), out


def test_order_failures_and_too_slow_then_nothing_twice(make):
    m = make([("a", "-", "echo == part 7; exit 1"), ("after_a", "a", "true"), ("slow", "-", "sleep 50", 0), ("b", "-", "sleep 0.5"), ("c", "b", "true"), ("later", "c", "true", 5, 100, "-")])
    m.start().until(lambda: m.there("done") == ["b", "c"])
    m.until(lambda: "nothing to start" in m.now())
    assert m.calls() == ["a", "slow", "b", "c"] and m.there("failed") == ["a", "slow"]
    assert "exit 1" in (m.q / "failed/a").read_text() and "too slow" in (m.q / "failed/slow").read_text()
    rc, s = m("status")
    assert rc == 0 and len(s.splitlines()) == 10, s
    for part in ("QUEUE runs", "after_a needs a", "a: exit 1", "to do:       after_a", "later (not ready)", "sisters 0 of 18", "twin A not trained"):
        assert part in s, s
    assert m("run", "ok")[0] == 2                                              # a second copy
    m.stop()
    assert "QUEUE NOT RUNNING" in m("status")[1]
    m.start("the same command").until(lambda: "nothing to start" in m.now())
    time.sleep(0.5)
    assert m.calls() == ["a", "slow", "b", "c"]
    (m.q / "failed/a").unlink()                                                # try again by hand
    m.until(lambda: m.calls()[-1] == "a" and m.there("failed") == ["a", "slow"])


def test_one_at_a_time_and_a_stop_in_the_middle(make):
    m = make([("a", "-", "echo == part 3; echo $$ > $D/pid; sleep 40"), ("b", "-", "sleep 40")])
    m.start().until(lambda: m.calls() == ["a"])
    time.sleep(1)
    s = m("status")[1]
    assert m.calls() == ["a"] and "job a: 0 of at most 5 min" in s and "== part 3" in s
    m.stop()
    assert not Path("/proc", (m.d / "pid").read_text().strip()).exists() and m.there("done") == m.there("failed") == []
    m.start().until(lambda: m.calls() == ["a", "a"])                           # it goes on with the unfinished job


def test_only_approved_lines_run(make):
    m = make([("a", "-", "true"), ("b", "-", "sleep 3"), ("c", "-", "true")])
    m.start().until(lambda: m.calls() == ["a", "b"])
    with (m.q / "list.txt").open("a") as f:
        f.write(m.line("sneaked", "-", "true"))
    more = m.d / "more.txt"
    more.write_text(m.line("d", "c", "true"))
    for a, why in ((("add", " ", more), "no approval text"), (("add", "ok", "/nowhere"), "no file")):
        rc, out = m(*a)
        assert rc == 2 and why in out
    assert m("add", "a yes of its own", more)[0] == 0
    assert m("add", "again", more)[0] == 2                                     # the name is there already
    m.until(lambda: m.there("done") == ["a", "b", "c", "d"])
    assert "sneaked (no approval)" in m("status")[1] and "sneaked does not run: no approval" in m.report() and m.calls() == ["a", "b", "c", "d"]
    assert [x.split(" ", 3)[3] for x in (m.q / "approved.txt").read_text().splitlines()] == ["a: stand-in text", "b: stand-in text", "c: stand-in text", "d: a yes of its own"]
    m.stop()
    m.start("a new start approves nothing").until(lambda: "nothing to start" in m.now())
    assert "sneaked" not in m.calls()


def test_a_changed_script_or_commit_does_not_run(make):
    m = make([("a", "-", "sleep 2"), ("b", "-", "true")])
    m.start().until(lambda: m.calls() == ["a"])
    keep = m.job.read_text()
    m.job.write_text(keep + "# changed\n")
    m.until(lambda: "b does not run: its script or worktree changed" in m.report())
    git(m.code, "commit", "-qam", "changed")                                   # clean again, but not the approved file
    time.sleep(0.6)
    m.job.write_text(keep)
    git(m.code, "commit", "-qam", "the old file, another commit")
    time.sleep(0.6)
    assert m.calls() == ["a"]
    git(m.code, "checkout", "-q", m.commit)
    m.until(lambda: m.there("done") == ["a", "b"])


@pytest.mark.parametrize("name", ["bash x/go2_sisters.sh record", "bash x/go2_twin.sh workstation"])
def test_waits_for_the_sisters_and_the_twin_also_between_their_parts(make, name):
    m = make([("a", "sisters", "true"), ("b", "-", "sleep 1.5"), ("c", "-", "true")])
    p = m.process(name, m.ws / "wt/other")                                     # only the launcher lives: no simulator, no trainer
    m.start().until(lambda: "waiting to start b: another project job runs" in m.now())
    time.sleep(0.6)
    assert m.calls() == []
    p.kill()
    p.wait()
    m.until(lambda: m.calls() == ["b"])
    p = m.process(name, m.ws / "wt/other")                                     # it comes back while our job runs: we go
    m.until(lambda: "PAUSED b" in m.report())
    p.kill()
    p.wait()
    m.until(lambda: m.there("done") == ["b", "c"])
    m.until(lambda: "a needs the 18 recordings" in m.now())
    for w in ("ON2001", "ON2002", "ON2003", "OFF2001", "OFF2002", "OFF2003"):
        for r in (1, 2, 3):
            f = m.ws / f"wt/sisters2/logs/p2/sisters_rec_{r}/{w}_r{r}/summary.json"
            f.parent.mkdir(parents=True)
            f.write_text("{}")
    m.until(lambda: m.there("done") == ["a", "b", "c"])


def test_memory_and_t37(make):
    m = make([("a", "-", "sleep 2"), ("big", "-", "true", 5, 21000)])
    m.free(8191)
    tests = m.process("python x/eval_episode_made_up.py", m.ws / "wt/t37")
    m.start().until(lambda: "only 8191 MiB of GPU memory free, 8192 needed" in m.now())
    m.free(8192)
    m.until(lambda: m.calls() == ["a"])
    m.free(3071)
    m.until(lambda: "PAUSED a" in m.report() and "3072 must stay free" in m.report())
    m.free(9000)
    m.until(lambda: m.calls() == ["a", "a"])
    train = m.process(f"python x/{TRAIN}", m.ws / "wt/t37")
    m.until(lambda: m.report().count("PAUSED a") == 2 and "T37 trains" in m.report())
    assert train.poll() is None and tests.poll() is None                       # never touched
    train.kill()
    train.wait()
    m.until(lambda: m.there("done") == ["a"])
    m.until(lambda: "9000 MiB of GPU memory free, 21000 needed" in m.now())
    m.free(21000)
    m.until(lambda: m.there("done") == ["a", "big"])


def test_t37_with_11_trainings_five_stops_and_the_end_time(make):
    m = make([("a", "-", "sleep 30"), ("b", "-", "true"), ("long", "-", "true", 5000)])
    f = m.ws / "wt/t37/logs/p2/t37_replication_1224_0827/train/11.json"
    f.unlink()
    m.start().until(lambda: "does not show 12 of 12" in m.now())
    f.write_text("{}")
    for k in range(5):
        m.until(lambda: len(m.calls()) == k + 1)
        m.free(100)
        m.until(lambda: m.report().count("PAUSED a") == k + 1)
        m.free(9000)
    m.until(lambda: m.there("done") == ["b"])
    m.until(lambda: "long does not fit before the end" in m.now())
    assert "stopped 5 times" in (m.q / "failed/a").read_text()
    m.stop()
    m.start(END=str(int(time.time()) + 2))
    assert m.p.wait(20) == 0 and "end time" in m.report()


def test_hourly_line(make):
    m = make([("a", "-", "echo Learning iteration 41/300; sleep 5")])
    m.start(HOUR="1").until(lambda: m.report().count("job a: 0 of at most 5 min | Learning iteration 41/300 | GPU free 20000 MiB") >= 2)


# ----------------------------------------------------------------------------------------------- the real list and the real job script
def test_the_list_names_the_job_script_as_it_is():
    rows = [[y.strip() for y in x.split("|")] for x in (MB / "go2_queue_list.txt").read_text().splitlines() if x[0] != "#"]
    assert [r[0] for r in rows] == ["w2_restore", "w2_sisters", "w4_ON8201", "w4_ON8202", "w4_OFF8203", "w4_recordings", "w6_later"]
    assert {r[4] for r in rows[:-1]} == {"44ed66fbfe9e"} and rows[-1][4] == "-" and all(int(r[2]) >= 8192 for r in rows)      # the first list belongs to the checkout wt/ws-queue
    more = [[y.strip() for y in x.split("|")] for x in (MB / "go2_queue_lines_w2b.txt").read_text().splitlines() if x[0] != "#"]
    assert [r[1] for r in more] == ["sisters", "w2_restore,w2_more_rec"] and all(r[4] == sha(MB / "go2_queue_jobs.sh")[:12] and r[5].startswith("wt/ws-queue-more/") for r in more)


STUB = r'''#!/bin/bash
# stands for python.sh: the simulator, the trainer and the tools leave their files; every call is written down
echo "gpu=$CUDA_VISIBLE_DEVICES $(basename "$1") ${*:2}" >> $D/calls
get() { local k=$1; shift; while [ $# -gt 0 ]; do [ "$1" = "$k" ] && { echo "$2"; return; }; shift; done; }
O=$(get --out "$@")
case "$1 $2" in
  -c*) echo "mbrl=$CODE_IS/source/mbrl/mbrl/__init__.py";;
  *made_up_rec.py*|*moments_sim.py*) N=$(basename "$O"); [ "$N" != "$(cat $D/breaks 2>/dev/null)" ] || { mkdir -p "$O"; exit 0; }
    mkdir "$O" || exit 1; echo '{"complete": true}' > "$O/result.json"; touch "$O/runs_$N.npz";;
  *lib.py*verdict) N=$(($# - 2)); if [ $N -lt "$(cat $D/enough)" ]; then echo "x: TOO FEW (3 falls of 30)"; else echo "x: $(cat $D/verdict)"; fi;;
  *own.py*pick) mkdir "$O"; touch "$O/ON2001_r1.npz" "$O/OFF2003_r2.npz"; echo {} > "$O/moments.json";;
  *own.py*score) mkdir "$O"; echo reading > "$O/same_moments.txt";;
  *cousins.py*plan) echo {} > "$O/plan.json";;
  *cousins.py*command) for i in $(seq 12); do echo "arg a$i"; done;;
  *cousins.py*trained) N=$(get --name "$@"); [ -f "$O/train/$N.log" ] && grep -q finished "$O/train/$N.log";;
  *made_up_tr.py*) mkdir -p logs/offline/go2_flat/x_8201; [ -e $D/trainer_dies ] || echo finished;;
  *sisters.py*list) echo "$SISTERS_FIRST_ROUND" > "$O/first_round"; printf 'ON2001_r4 7381 /p\nOFF2003_r6 7398 /q\n' > "$O/jobs.txt";;
  *sisters.py*summary) touch "$O/$(get --tag "$@")/summary.json";;
  *cousins.py*list) printf 'ON8201_r1 8211 /p\nOFF8203_r2 8216 /q\n' > "$O/recordings/jobs.txt";;
  *cousins.py*summary) touch "$O/recordings/$(get --tag "$@")/summary.json";;
esac
'''


@pytest.fixture
def job(tmp_path):
    ws, code = tmp_path / "ws", tmp_path / "ws/wt/ws-queue"
    up = ws / "Uncertainty-Aware-Robotic-World-Model-Go2/upstream"
    (code / REL).mkdir(parents=True)
    (up / "rsl_rl_rwm").mkdir(parents=True)
    (up / "rsl_rl_rwm/x").write_text("x")
    for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"]):
        git(up / "rsl_rl_rwm", *c)
    s2 = up / "robotic_world_model/logs/rsl_rl/unitree_go2_flat/2026-11-15_23-53-53_start_unitree_s2/model_3999.pt"
    s2.parent.mkdir(parents=True)
    s2.write_text("s2")
    text = (MB / "go2_queue_jobs.sh").read_text()
    for a, b in (("e1_train.py", TRAIN), ("go2_branch_record.py", "made_up_rec.py"), ("6b4eaf6ed352", git(up / "rsl_rl_rwm", "rev-parse", "--short=12", "HEAD")), ("bb9d12414f46", sha(s2)[:12])):
        assert a in text
        text = text.replace(a, b)
    script = code / REL / "go2_queue_jobs.sh"
    script.write_text(text)
    py = tmp_path / "py"
    py.write_text(STUB)
    py.chmod(0o755)
    (tmp_path / "enough").write_text("2")
    (tmp_path / "verdict").write_text("PASS")

    def run(*a, **k):
        r = subprocess.run(["bash", str(script), *a], env={**os.environ, "WS": str(ws), "PY": str(py), "D": str(tmp_path), "CODE_IS": str(code), "QUEUE_JOB": "x", **k}, capture_output=True, text=True, timeout=60)
        calls = (tmp_path / "calls").read_text().splitlines() if (tmp_path / "calls").exists() else []
        (tmp_path / "calls").unlink(missing_ok=True)
        return r.returncode, r.stdout + r.stderr, [c for c in calls if "find_spec" not in c]
    run.d, run.base = tmp_path, code / "logs/p2"
    return run


def test_jobs_run_only_in_the_queue(job):
    assert job("restore", QUEUE_JOB="")[0] == 2 and job("x")[0] == 2 and job("restore", CODE_IS="/elsewhere")[0] == 2


@pytest.mark.parametrize("verdict,enough,result,rc", [("PASS", 2, "PASS", 0), ("FAIL", 1, "FAIL", 1), ("PASS", 9, "NOT DECIDED", 1)])
def test_restore(job, verdict, enough, result, rc):
    (job.d / "verdict").write_text(verdict)
    (job.d / "enough").write_text(str(enough))
    got, out, calls = job("restore")
    assert got == rc and (job.base / "w2_restore/report.txt").read_text() == f"RESTORE RESULT: {result}\n", out
    recs = [c for c in calls if "made_up_rec" in c]
    assert len(recs) == min(enough, 6) and all(c.startswith("gpu=0 ") and f"--seed {8221 + i}" in c and "--friction-scale 0.30" in c for i, c in enumerate(recs))
    assert [c for c in job("restore")[2] if "made_up_rec" in c] == []          # finished recordings stay


def test_sisters_go_on_after_a_broken_start(job):
    (job.d / "breaks").write_text("ON2001_r1")
    rc, out, calls = job("sisters_sim")
    assert rc == 1 and "did not finish ON2001_r1" in out
    (job.d / "breaks").write_text("")
    rc, out, calls = job("sisters_sim")
    assert rc == 0 and "pick --base" not in " ".join(calls), out
    assert [c.split()[1] for c in calls] == ["go2_same_moments_sim.py", "go2_sisters_own.py"] and calls[-1].startswith("gpu= ")
    assert len(list((job.base / "w2_sisters/sim").glob("ON2001_r1.unfinished_*"))) == 1


def test_three_more_rounds_of_the_sisters(job):
    rc, out, calls = job("sisters_more")
    assert rc == 0, out
    assert [c.split()[1:3] for c in calls if "made_up_rec" not in c] == [["go2_sisters.py", "list"], ["go2_sisters.py", "summary"], ["go2_sisters.py", "summary"]] and sum(c.startswith("gpu=0 ") for c in calls) == 2
    assert (job.base / "sisters_rec_more/first_round").read_text() == "4\n" and [c for c in job("sisters_more")[2]] == []      # finished ones stay
    rc, out, calls = job("sisters_more_sim")
    assert rc == 0 and f"--base {job.base} --restore {job.base.parents[1].parent}/ws-queue/logs/p2/w2_restore" in calls[0], (out, calls)
    assert (job.base / "w2_sisters_more/score/same_moments.txt").is_file() and not (job.base / "w2_sisters").exists()


def test_cousin_and_recordings(job):
    (job.d / "trainer_dies").write_text("")
    rc, out, _ = job("cousin", "ON8201")
    assert rc == 1 and "does not count" in out
    (job.d / "trainer_dies").unlink()
    rc, out, calls = job("cousin", "ON8201")
    assert rc == 0 and f"gpu=0 {TRAIN} " + " ".join(f"a{i}" for i in range(1, 13)) in calls, out
    c = job.base / "w4_cousins"
    assert len(list((c / "logs/offline/go2_flat").glob("x_8201.unfinished_*"))) == 1 and len(list((c / "train").iterdir())) == 2
    assert not any(TRAIN in x for x in job("cousin", "ON8201")[2])             # trained once
    rc, out, calls = job("cousins_rec")
    assert rc == 0 and [x.split("--seed ")[1][:4] for x in calls if "made_up_rec" in x] == ["8211", "8216"], out
    assert not any("made_up_rec" in x for x in job("cousins_rec")[2])
