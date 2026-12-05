"""Bridges must locate the binary in their own checkout, not the user home."""
import runpy
import unittest
from pathlib import Path


class ScriptPathsTest(unittest.TestCase):
    def test_binary_is_checkout_relative(self):
        root = Path(__file__).resolve().parents[1]
        for script in ("bridge/stablehlo_to_axiom.py", "bridge/xlaxiom_bridge.py", "benchmarks/edge_suite.py"):
            with self.subTest(script=script):
                namespace = runpy.run_path(str(root / script))
                self.assertEqual(namespace["BIN"], root / "target/release/axiom-lab")


if __name__ == "__main__":
    unittest.main()
