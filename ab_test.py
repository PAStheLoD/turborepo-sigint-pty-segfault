#!/usr/bin/env python3
"""A/B significance test for the turbo SIGINT-teardown SIGSEGV.

Drives `turbo run start-dev` under a real pty, waits for the persistent tasks
to come up, then sends a genuine Ctrl-C (the 0x03 byte through the tty line
discipline -> SIGINT to turbo's foreground group). Each trial is classified as:

  * segv   - turbo terminated by SIGSEGV        (the bug)
  * clean  - turbo exited normally
  * other  - some other signal / timed out / never became ready
  * missed - (orthogonal flag) a task child was left listening after turbo went
             away, i.e. turbo failed to reap its persistent tasks

It interleaves trials across two turbo versions (each installed into its own
isolated copy of this repo, so only the turbo version differs) and, after a
minimum number of trials, runs a two-sided Fisher's exact test on the 2x2
"version x crashed" table. It stops as soon as p < alpha (or hits --max).

Pure standard library. Linux/macOS (needs pty + /proc-style os.getsid cleanup).

Usage:
    python3 ab_test.py                       # 2.9.18  vs  2.10.3
    python3 ab_test.py 2.9.18 2.10.4-canary.1
    python3 ab_test.py --min 8 --max 200 --alpha 0.05 --settle 1.0

Caveat (optional stopping): peeking after every round and stopping at the first
p < alpha inflates the false-positive rate. --min guards the early rounds, and
the effect here is large (one version ~never crashes, the other often does), so
p collapses well below alpha with margin. The final table is printed so you can
judge the effect size, not just the p-value.
"""
import argparse
import json
import os
import pty
import select
import shutil
import signal
import socket
import sys
import time
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
# Copies live OUTSIDE the kit repo, so turbo can't walk up and re-exec the
# parent repo's turbo when run from inside a copy.
COPIES_BASE = os.path.join(os.path.dirname(HERE), ".turbo-abtest-copies")
SRC_ITEMS = ["apps", "packages", "package.json", "turbo.json", ".npmrc"]
PORTS = [9101, 9102]          # app-a, app-b
N_EXPECT = len(PORTS)         # how many "listening on" lines == ready

# The harness's own session. kill_session() must NEVER target this, or it would
# SIGKILL our own shell/parent/self (a suicide we hit via a getsid race).
SELF_SID = os.getsid(0)
SELF_PID = os.getpid()


# ----------------------------------------------------------------------------
# environment prep: one isolated copy of the repo per turbo version
# ----------------------------------------------------------------------------
def prepare_copy(version):
    """Return the path to a repo copy whose repo-local turbo == `version`."""
    dst = os.path.join(COPIES_BASE, version)
    if os.path.isdir(dst) and installed_version(dst) == version:
        return dst
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    for item in SRC_ITEMS:
        s = os.path.join(HERE, item)
        d = os.path.join(dst, item)
        if os.path.isdir(s):
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
    # pin the turbo version, then install
    pkg_path = os.path.join(dst, "package.json")
    with open(pkg_path) as f:
        pkg = json.load(f)
    pkg["devDependencies"] = {"turbo": version}
    # Older turbo (<=2.9.x) resolves workspaces via the LEGACY `packageManager`
    # field and doesn't understand `devEngines.packageManager`. Set both so
    # every version under test actually runs (otherwise the old one exits
    # immediately and the comparison is confounded).
    if "packageManager" not in pkg:
        de = pkg.get("devEngines", {}).get("packageManager", {})
        name = de.get("name", "npm")
        ver = de.get("version", "11.16.0")
        pkg["packageManager"] = f"{name}@{ver}"
    with open(pkg_path, "w") as f:
        json.dump(pkg, f, indent=2)
    print(f"[prep] installing turbo@{version} into {dst} ...", flush=True)
    rc = os.system(
        f"cd {dst!r} && npm install --no-audit --no-fund --loglevel=error >/dev/null 2>&1"
    )
    got = installed_version(dst)
    if rc != 0 or got != version:
        sys.exit(f"[prep] FAILED to install turbo@{version} (got {got!r}, rc={rc})")
    print(f"[prep] {dst} -> turbo {got}", flush=True)
    return dst


def installed_version(copy_dir):
    """turbo --version, run *inside* the copy so it resolves that copy's turbo."""
    bin_path = os.path.join(copy_dir, "node_modules", ".bin", "turbo")
    if not os.path.exists(bin_path):
        return None
    try:
        r = os.popen(f"cd {copy_dir!r} && node_modules/.bin/turbo --version 2>/dev/null").read().strip()
        return r or None
    except Exception:
        return None


# ----------------------------------------------------------------------------
# cleanup helpers (pure python, no external tools)
# ----------------------------------------------------------------------------
def kill_session(sid):
    """SIGKILL every process in session `sid` (turbo + its orphaned tasks).

    Hard guard: refuse to act on our OWN session, and never signal our own pid.
    A getsid() race once made `sid` the parent session and this killed the
    harness's shell + parent + self.
    """
    if not sid or sid == SELF_SID:
        return
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == SELF_PID:
            continue
        try:
            if os.getsid(pid) == sid:
                os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def ports_listening():
    """True for each PORT that still accepts a connection (orphaned task)."""
    alive = []
    for p in PORTS:
        try:
            with socket.create_connection(("127.0.0.1", p), 0.2):
                alive.append(p)
        except OSError:
            pass
    return alive


def wait_ports_free(timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if not ports_listening():
            return True
        time.sleep(0.2)
    return False


# ----------------------------------------------------------------------------
# one trial
# ----------------------------------------------------------------------------
def run_trial(copy_dir, settle=1.0, ready_timeout=25.0, exit_timeout=8.0):
    bin_path = os.path.join(copy_dir, "node_modules", ".bin", "turbo")
    pid, master = pty.fork()
    if pid == 0:
        os.chdir(copy_dir)
        os.execv(bin_path, [bin_path, "run", "start-dev"])
        os._exit(127)

    # pty.fork() ran setsid() in the child, so the child IS its own session
    # leader and its session id == its pid. Use that directly: reading
    # os.getsid(pid) here races the child's setsid() and can return the PARENT
    # session, which kill_session() would then wipe out (killing this harness).
    sid = pid

    buf = b""
    ready = False
    end = time.time() + ready_timeout
    while time.time() < end:
        r, _, _ = select.select([master], [], [], 0.3)
        if master in r:
            try:
                c = os.read(master, 65536)
            except OSError:
                c = b""
            if not c:
                break
            buf += c
            if buf.count(b"listening on") >= N_EXPECT:
                ready = True
                break

    if not ready:
        _drain_and_reap(master, pid, 2.0)
        kill_session(sid)
        wait_ports_free()
        return {"outcome": "other", "detail": "never-ready", "missed": False}

    time.sleep(settle)                       # settle into steady-state TUI input
    try:
        os.write(master, b"\x03")            # <-- the genuine Ctrl-C keystroke
    except OSError:
        pass

    status = _drain_and_reap(master, pid, exit_timeout)

    # detect orphaned task children BEFORE we clean up
    time.sleep(0.6)
    missed = bool(ports_listening())

    if status is None:                       # never exited -> hang
        kill_session(sid)
        wait_ports_free()
        return {"outcome": "other", "detail": "hang", "missed": missed}

    if os.WIFSIGNALED(status):
        s = os.WTERMSIG(status)
        outcome = "segv" if s == signal.SIGSEGV else "other"
        detail = signal.Signals(s).name
    elif os.WIFEXITED(status):
        outcome = "clean"
        detail = f"exit:{os.WEXITSTATUS(status)}"
    else:
        outcome, detail = "other", "unknown"

    kill_session(sid)                        # reap any survivors
    wait_ports_free()
    return {"outcome": outcome, "detail": detail, "missed": missed}


def _drain_and_reap(master, pid, timeout):
    """Keep reading the pty (so turbo never blocks on write) until it exits."""
    end = time.time() + timeout
    status = None
    while time.time() < end:
        r, _, _ = select.select([master], [], [], 0.2)
        if master in r:
            try:
                if not os.read(master, 65536):
                    pass
            except OSError:
                pass
        try:
            wpid, st = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                status = st
                break
        except ChildProcessError:
            break
    try:
        os.close(master)
    except OSError:
        pass
    return status


# ----------------------------------------------------------------------------
# stats: two-sided Fisher's exact test on a 2x2 table
# ----------------------------------------------------------------------------
def fisher_exact_two_sided(a, b, c, d):
    """Table [[a,b],[c,d]]; returns the two-sided p-value."""
    n = a + b + c + d
    if n == 0:
        return 1.0
    r1, c1, c2 = a + b, a + c, b + d

    def prob(x):                 # P(cell a == x) given fixed margins
        return comb(c1, x) * comb(c2, r1 - x) / comb(n, r1)

    p_obs = prob(a)
    lo, hi = max(0, r1 - c2), min(r1, c1)
    total = 0.0
    for x in range(lo, hi + 1):
        px = prob(x)
        if px <= p_obs * (1 + 1e-9):
            total += px
    return min(1.0, total)


# ----------------------------------------------------------------------------
# main: interleave trials until significant
# ----------------------------------------------------------------------------
def summarize(rec):
    n = len(rec)
    segv = sum(1 for r in rec if r["outcome"] == "segv")
    clean = sum(1 for r in rec if r["outcome"] == "clean")
    other = sum(1 for r in rec if r["outcome"] == "other")
    missed = sum(1 for r in rec if r["missed"])
    return n, segv, clean, other, missed


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("versions", nargs="*", default=["2.9.18", "2.10.4-canary.1"],
                    help="two turbo versions to compare (default: 2.9.18 2.10.4-canary.1)")
    ap.add_argument("--min", type=int, default=8,
                    help="min trials per version before testing (default 8)")
    ap.add_argument("--max", type=int, default=200,
                    help="max trials per version (default 200)")
    ap.add_argument("--alpha", type=float, default=0.05, help="significance (default 0.05)")
    ap.add_argument("--settle", type=float, default=1.0,
                    help="seconds to wait after ready before ^C (default 1.0)")
    ap.add_argument("--state", default=".abtest_state.json",
                    help="JSON file to accumulate trials across runs (resumable)")
    ap.add_argument("--budget", type=float, default=None,
                    help="stop after this many seconds (resume by re-running); "
                         "lets long runs survive a wall-clock cap")
    args = ap.parse_args()

    versions = args.versions
    if len(versions) != 2:
        sys.exit("need exactly two versions to compare")

    print(f"# turbo SIGINT-teardown A/B: {versions[0]}  vs  {versions[1]}")
    print(f"# ports={PORTS}  min={args.min}  max={args.max}  alpha={args.alpha}  settle={args.settle}s\n")

    copies = {v: prepare_copy(v) for v in versions}
    if not wait_ports_free(3):
        print("[warn] ports not free at start; killing stragglers")
        for p in PORTS:
            os.system(f"fuser -k {p}/tcp >/dev/null 2>&1")
        wait_ports_free()

    # resume prior trials from state, if any
    rec = {v: [] for v in versions}
    if os.path.exists(args.state):
        try:
            with open(args.state) as f:
                saved = json.load(f)
            for v in versions:
                rec[v] = saved.get(v, [])
            resumed = sum(len(rec[v]) for v in versions)
            if resumed:
                print(f"[resume] loaded {resumed} prior trials from {args.state}")
        except Exception as e:
            print(f"[resume] ignoring unreadable state ({e})")

    def save_state():
        tmp = args.state + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f)
        os.replace(tmp, args.state)

    t_start = time.time()
    rnd = 0
    print("round | " + " | ".join(f"{v:>16}" for v in versions) + " |    p-value")
    print("-" * 72)
    while True:
        rnd += 1
        # alternate which version leads each round to cancel ordering/thermal bias
        order = versions if rnd % 2 else versions[::-1]
        for v in order:
            r = run_trial(copies[v], settle=args.settle)
            rec[v].append(r)
        save_state()

        cells = []
        for v in versions:
            n, segv, clean, other, missed = summarize(rec[v])
            cells.append(f"{segv}/{n} segv{'*' + str(missed) + 'm' if missed else ''}")
        min_n = min(len(rec[v]) for v in versions)

        p = None
        if min_n >= args.min:
            a = sum(1 for r in rec[versions[0]] if r["outcome"] == "segv")
            b = len(rec[versions[0]]) - a
            c = sum(1 for r in rec[versions[1]] if r["outcome"] == "segv")
            d = len(rec[versions[1]]) - c
            p = fisher_exact_two_sided(a, b, c, d)

        pstr = f"{p:.2e}" if p is not None else "(warming up)"
        print(f"{rnd:5d} | " + " | ".join(f"{cc:>16}" for cc in cells) + f" | {pstr}",
              flush=True)

        if p is not None and p < args.alpha:
            print(f"\n=> SIGNIFICANT at alpha={args.alpha} (p={p:.3e}) after "
                  f"{min_n} trials/version.")
            break
        if min_n >= args.max:
            print(f"\n=> reached --max={args.max} without p<{args.alpha} "
                  f"(final p={pstr}).")
            break
        if args.budget is not None and time.time() - t_start >= args.budget:
            print(f"\n=> time budget {args.budget:.0f}s reached at {min_n} "
                  f"trials/version (p={pstr}); re-run to accumulate more.")
            break

    # final report
    print("\n================ final ================")
    for v in versions:
        n, segv, clean, other, missed = summarize(rec[v])
        rate = f"{segv/n:.1%}" if n else "n/a"
        details = {}
        for r in rec[v]:
            details[r["detail"]] = details.get(r["detail"], 0) + 1
        dstr = ", ".join(f"{k}={c}" for k, c in sorted(details.items()))
        print(f"turbo {v:>18}: n={n:3d}  segv={segv:3d} ({rate})  "
              f"clean={clean:3d}  other={other:3d}  missed-children={missed:3d}")
        print(f"{'':>24}   details: {dstr}")
    a = sum(1 for r in rec[versions[0]] if r["outcome"] == "segv")
    b = len(rec[versions[0]]) - a
    c = sum(1 for r in rec[versions[1]] if r["outcome"] == "segv")
    d = len(rec[versions[1]]) - c
    print(f"\n2x2 (segv, not-segv):")
    print(f"  {versions[0]:>18}: [{a}, {b}]")
    print(f"  {versions[1]:>18}: [{c}, {d}]")
    print(f"  two-sided Fisher exact p = {fisher_exact_two_sided(a,b,c,d):.4e}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[interrupted]")
        for p in PORTS:
            os.system(f"fuser -k {p}/tcp >/dev/null 2>&1")
