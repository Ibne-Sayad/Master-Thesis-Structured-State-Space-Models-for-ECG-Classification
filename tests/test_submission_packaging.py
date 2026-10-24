"""Small, temporary-file tests for submission preservation and archive safety."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import patch

from scripts import prepare_submission as package
from scripts import restore_submission as restore


class SubmissionSafetyTests(unittest.TestCase):
    def test_reject_archive_path_escape(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            for name in ('../outside', '/absolute', 'C:/outside', 'a/../../outside', 'a\\outside'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    restore.safe_member(root, name)
            self.assertEqual(restore.safe_member(root, 'runs/example.json'), root / 'runs/example.json')

    def test_resnet_zero_shot_json_is_selected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            name = 'runs/Phase 4.1/phase3_zero_shot/resnet1d/resnet1d_ptbxl_to_cpsc2018.json'
            p = root / name
            p.parent.mkdir(parents=True)
            p.write_text('{}', encoding='utf-8')
            with patch.object(package, 'ROOT', root):
                selected = package.selected_files()
            self.assertEqual(selected[name], ('small', 'run_evidence'))

    def test_archive_receiver_does_not_require_unextracted_jsons(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            out = root / 'submission'
            out.mkdir()
            saved = {'raw_json_artifacts': 98, 'artifact_paths': ['runs/not_extracted/test_metrics.json']}
            (out / 'initial_validation.json').write_text(json.dumps({'saved_results': saved}), encoding='utf-8')
            with patch.object(package, 'ROOT', root), patch.object(package, 'OUT', out), \
                 patch.object(package, 'validate_saved_results', side_effect=AssertionError('must not run before extraction')):
                result, scope = package.verifier_result_checks()
            self.assertEqual(result, saved)
            self.assertFalse(scope['performed_on_local_jsons'])
            self.assertEqual(scope['missing_local_json_count'], 1)

    def test_refuse_existing_restore_destination(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            with self.assertRaises(FileExistsError):
                restore.restore(root / 'missing_package', root)

    def test_archive_round_trip_hashes_preservation_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            out = root / 'submission'
            (out / 'archives').mkdir(parents=True)
            contents = {'runs/example/test_metrics.json': b'{"test_macro_f1":0.5}\n',
                        'runs/example/best.pt': b'unit-test-payload-only'}
            records = []
            for name, data in contents.items():
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                records.append({'path': name, 'tier': 'large' if name.endswith('.pt') else 'small',
                                'role': 'test_fixture', 'bytes': len(data), 'mtime_ns': p.stat().st_mtime_ns,
                                'sha256': hashlib.sha256(data).hexdigest()})
            for name in package.METADATA:
                (out / name).write_text('{}\n', encoding='utf-8')
            with (out / 'inventory.csv').open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(records[0]));w.writeheader();w.writerows(records)
            (out / 'SHA256SUMS').write_text(''.join(f"{r['sha256']}  {r['path']}\n" for r in records), encoding='utf-8')
            (out / 'METADATA_SHA256SUMS').write_text(''.join(f'{package.sha256(out / name)}  submission/{name}\n' for name in package.METADATA), encoding='utf-8')
            with patch.object(package, 'ROOT', root), patch.object(package, 'OUT', out), \
                 patch.object(package.shutil, 'disk_usage', return_value=type('Usage', (), {'free': 10 * 1024**3})()), \
                 patch.object(package, 'validate_saved_results', return_value={'raw_json_artifacts': 98}), \
                 patch.object(package, 'validate_source', return_value={'test_fixture': True}):
                archives = [package.archive(tier, records) for tier in ('small', 'large')]
                (out / 'archive_index.json').write_text(json.dumps({'archives': archives}), encoding='utf-8')
                with self.assertRaises(FileExistsError):
                    package.archive('small', records)
                package.verify(originals=True)
                self.assertTrue(json.loads((out / 'validation_report.json').read_text())['original_files_preserved'])
                destination = root / 'restored'
                restore.restore(out, destination)
                for name, data in contents.items():
                    self.assertEqual((root / name).read_bytes(), data)
                    self.assertEqual((destination / name).read_bytes(), data)
                # Deliberately corrupt only the temporary archive, never an original.
                large = out / 'archives/large_evidence.tar'
                with large.open('r+b') as f:
                    f.seek(0);f.write(b'X')
                with self.assertRaises((ValueError, tarfile.ReadError)):
                    package.verify()
                for name, data in contents.items():
                    self.assertEqual((root / name).read_bytes(), data)


if __name__ == '__main__':
    unittest.main()
