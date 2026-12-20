"""Check that this computer can run the study.
Command:  python 04_src/00_check_env.py
Output:   a short report on screen. Nothing is written."""
import importlib
import os
import platform
import shutil
import sys

from common import ROOT, done, say

NEEDED = {"numpy": "1.24", "pandas": "2.0", "scipy": "1.11", "sklearn": "1.3", "yaml": "6.0",
          "matplotlib": "3.7"}
OPTIONAL = {"torch": "Baseline 1 training runs", "pyarrow": "reading Parquet caches",
            "pyepo": "two published decision-aware losses", "pytest": "running the tests"}


def main():
    ok = True
    say(f"Computer : {platform.system()} {platform.release()} ({platform.machine()})")
    say(f"Python   : {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        ok = False
        say("  PROBLEM: Python 3.10 or newer is needed. Install a newer Python.")
    for name, minimum in NEEDED.items():
        try:
            mod = importlib.import_module(name)
            say(f"  {name:<11}{getattr(mod, '__version__', '?'):<10} (needs {minimum} or newer)")
        except ImportError:
            ok = False
            say(f"  {name:<11}MISSING    fix: pip install -r requirements.txt")
    for name, use in OPTIONAL.items():
        try:
            mod = importlib.import_module(name)
            say(f"  {name:<11}{getattr(mod, '__version__', '?'):<10} optional, for {use}")
        except ImportError:
            say(f"  {name:<11}not here   optional, for {use}")
    say(f"CPU cores: {os.cpu_count()}")
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        say(f"Memory   : {ram:.1f} GB" + ("" if ram >= 4 else "  (under 4 GB: use Google Colab)"))
    except (ValueError, OSError, AttributeError):
        say("Memory   : not read on this system. 4 GB is the minimum, 8 GB is comfortable.")
    free = shutil.disk_usage(ROOT).free / 1e9
    say(f"Free disk: {free:.1f} GB" + ("" if free >= 2 else "  (the demo needs about 1 GB)"))
    say(f"Git      : {'found' if shutil.which('git') else 'not found (needed for script 01 and GitHub)'}")
    try:
        import torch
        say(f"GPU      : {'yes, ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU is enough for the demo)'}")
    except ImportError:
        say("GPU      : not checked (PyTorch is optional)")
    say("Keys     : none needed. This study calls no paid service.")
    if not ok:
        sys.exit("\nFix the problems above, then run this script again.")
    done("this computer can run the demo.", "python 04_src/make_demo_data.py")


if __name__ == "__main__":
    main()
