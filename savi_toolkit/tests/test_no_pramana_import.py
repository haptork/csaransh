"""The product never imports the validation package: pramana imports savi, never the reverse."""
import ast
import unittest
from pathlib import Path

SAVI = Path(__file__).resolve().parents[1] / 'savi'


class NoPramanaImport(unittest.TestCase):
    def test_savi_does_not_import_pramana(self):
        offenders = []
        for path in sorted(SAVI.rglob('*.py')):
            if path.name.startswith('._'):
                continue
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    names = [node.module]
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.split('.')[0] == 'pramana':
                    names = [node.value]
                offenders += [f'{path.name}:{node.lineno} {n}' for n in names if n.split('.')[0] == 'pramana']
        self.assertEqual(offenders, [])

    def test_circuit_modules_left_the_product(self):
        for name in ('hcp_candidate_circuits.py', 'hcp_prism_walk.py', 'hcp_phase_flux.py', 'hcp_prismatic.py'):
            self.assertFalse((SAVI / name).exists(), name)


if __name__ == '__main__':
    unittest.main()
