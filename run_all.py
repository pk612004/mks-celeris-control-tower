"""One command for the whole pipeline.

    python run_all.py --raw student_data            # everything (~20 min on a laptop)
    python run_all.py --raw student_data --fast     # skip the backtest, reuse its last results

Steps: clean -> anomalies -> drivers -> model (backtest + final fit) -> forecast rules -> dashboard.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.join(HERE, "pipeline")


def run(args):
    t = time.time()
    print("\n>>> " + " ".join(args[1:]), flush=True)
    subprocess.run(args, check=True, cwd=PIPE)
    print("    done in %.0fs" % (time.time() - t), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(HERE, "student_data"), help="folder with the 7 challenge CSVs")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--fast", action="store_true", help="skip the backtest (needs an earlier full run)")
    a = ap.parse_args()
    raw, out = os.path.abspath(a.raw), os.path.abspath(a.out)
    py = [sys.executable, "-W", "ignore"]
    run(py + ["clean.py", "--raw", raw, "--out", out])
    run(py + ["anomalies.py", "--out", out])
    run(py + ["drivers.py", "--out", out])
    run(py + ["model.py", "--out", out] + (["--skip-backtest"] if a.fast else []))
    run(py + ["forecast.py", "--raw", raw, "--out", out])
    run(py + ["build_dashboard.py", "--raw", raw, "--out", out,
              "--dest", os.path.join(HERE, "dashboard", "control_tower.html")])
    print("\nSubmission: %s\nDashboard:  %s" % (os.path.join(out, "submission.csv"),
                                                os.path.join(HERE, "dashboard", "control_tower.html")))


if __name__ == "__main__":
    main()
