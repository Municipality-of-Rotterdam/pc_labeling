"""Execute actual browser helper functions against delayed/lost connections."""
from pathlib import Path
import subprocess


def test_browser_operation_and_sample_stability():
    root = Path(__file__).resolve().parents[1]
    subprocess.run(['node', '--test', str(root / 'tests/browser/operation_stability.cjs')], cwd=root, check=True)
