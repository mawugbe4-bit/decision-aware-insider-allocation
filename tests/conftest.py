"""Shared set-up for the tests. Run them with:  pytest -q"""
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "04_src"))


def load_script(name):
    """Import a numbered script, such as 02_build_person_weeks, as a module."""
    spec = importlib.util.spec_from_file_location(f"script_{name[:2]}", ROOT / "04_src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
