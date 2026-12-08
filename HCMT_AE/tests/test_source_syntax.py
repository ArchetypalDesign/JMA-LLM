import ast
import pathlib
import unittest


class TestSource(unittest.TestCase):
    def test_source_parses(self):
        path = pathlib.Path(__file__).resolve().parents[1] / "src" / "hcmt_ae_v5.py"
        ast.parse(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
