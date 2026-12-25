"""The product measures on its own: no other analysis code, no result of one, no second
reader of the atom file. savi/ and AnuVikar's Python wrapper import no outside structure
or dislocation tool and start no outside program; neither they nor AnuVikar's C++ name
DXA or OVITO. A stored FCC record without the fault stream is said to be so, never read
as "no partials"."""
import ast
import logging
import unittest
from pathlib import Path
from unittest.mock import patch

TK = Path(__file__).resolve().parents[1]
PYTHON = [TK / 'savi', TK / 'anuvikar' / 'pysrc']
NATIVE = [TK / 'anuvikar' / 'src', TK / 'anuvikar' / 'include']
OUTSIDE = {'pramana', 'ovito', 'ase', 'pymatgen', 'MDAnalysis', 'atomman', 'matscipy', 'subprocess'}
NAMES = ('dxa', 'ovito')


def sources(roots, suffixes):
    for root in roots:
        for path in sorted(root.rglob('*')):
            if path.suffix in suffixes and not path.name.startswith('._') and '__pycache__' not in path.parts:
                yield path


class SelfContained(unittest.TestCase):
    def test_no_outside_tool_is_imported_or_started(self):
        offenders = []
        for path in sources(PYTHON, {'.py'}):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    names = [node.module]
                elif isinstance(node, ast.Attribute) and node.attr in ('system', 'popen') \
                        and isinstance(node.value, ast.Name) and node.value.id == 'os':
                    names = ['subprocess']
                offenders += [f'{path.name}:{node.lineno} {n}' for n in names if n.split('.')[0] in OUTSIDE]
        self.assertEqual(offenders, [])

    def test_fcc_atom_handoff_is_absent(self):
        for p in sources(PYTHON + NATIVE, {'.py', '.cpp', '.hpp', '.h', '.inc'}):
            source = p.read_text(errors='replace')
            for symbol in ('pyFccCapture', 'pyFccAtoms', '_fcc_frame_atoms'):
                self.assertNotIn(symbol, source, str(p))

    def test_no_source_names_dxa_or_ovito(self):
        offenders = []
        for path in sources(PYTHON + NATIVE, {'.py', '.cpp', '.hpp', '.h', '.inc'}):
            for number, line in enumerate(path.read_text(errors='replace').splitlines(), 1):
                if any(name in line.lower() for name in NAMES):
                    offenders.append(f'{path.name}:{number}')
        self.assertEqual(offenders, [])


class StoredRecordWithoutStream(unittest.TestCase):
    def run_record(self, cascade):
        from savi import easy
        with patch('savi.migrate.load_and_migrate', return_value=[cascade]), \
                patch('savi.coord_labels.label_cascade_coordinates', side_effect=lambda c: c), \
                patch('savi.dissociation.annotate_cascade_dissociation', return_value={}), \
                patch('savi.shockley_faults.attach_shockley_faults', return_value={}), \
                patch('savi.rim_fault.attach_rim_fault_content', return_value={}), \
                patch('pathlib.Path.exists', return_value=True), patch('pathlib.Path.mkdir'):
            with self.assertLogs(easy.logger, logging.INFO) as log:
                out = easy.process_json('record.pickle', visualize=False, detect_partials=True,
                                        run_dislocation_analysis=False, run_ml_enrichment=False)
        return out[0], '\n'.join(log.output)

    def test_perfect_only_record_asked_for_partials_is_labelled(self):
        c, log = self.run_record(dict(structure='fcc', loops={}))
        self.assertEqual(c['fcc_partial_record']['status'], 'not_evaluated_cached_record')
        self.assertEqual(c['fcc_partial_record']['missing'], ['fault_patches', 'fault_jumps'])
        self.assertIn('detect_partials=True', log)

    def test_record_with_the_stream_carries_no_such_label(self):
        c, _ = self.run_record(dict(structure='fcc', loops={}, fault_patches=[], fault_jumps=[],
                                    fcc_partial_record=dict(status='not_evaluated_cached_record')))
        self.assertNotIn('fcc_partial_record', c)


if __name__ == '__main__':
    unittest.main()
