"""Open the control tower in the default browser. Nothing to install, nothing to run first:
the dashboard is a single offline HTML file built from the pipeline outputs already in outputs/.

    python open_dashboard.py
"""
import pathlib
import webbrowser

path = pathlib.Path(__file__).resolve().parent / "dashboard" / "control_tower.html"
if not path.exists():
    raise SystemExit("dashboard/control_tower.html not found - run `python run_all.py --fast` to rebuild it")
print("Opening", path)
webbrowser.open(path.as_uri())
