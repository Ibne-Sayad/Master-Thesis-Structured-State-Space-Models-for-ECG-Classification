"""Select, hash, archive, and verify thesis evidence without changing originals.

Run from the repository root in the project environment. No training/inference.
Generated files go only under submission/. Existing archives are never replaced.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'submission'
BLOCK = 8 * 1024 * 1024
METADATA = ('inventory.csv', 'SHA256SUMS', 'checkpoint_index.csv',
            'inventory_summary.json', 'source_review.csv',
            'environment_observed.json', 'initial_validation.json')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(BLOCK), b''):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def write_csv(name, rows, fields):
    with (OUT / name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def selected_files():
    chosen = {}
    def add(p, tier, role):
        p = Path(p)
        if not p.is_file() or '__pycache__' in p.parts or p.suffix == '.pyc':
            return
        if p.is_symlink() or not p.resolve().is_relative_to(ROOT):
            raise ValueError(f'Refusing non-local or linked input: {p}')
        rel = p.relative_to(ROOT).as_posix()
        value = (tier, role)
        if rel in chosen and chosen[rel] != value:
            raise ValueError(f'Conflicting selection: {rel}')
        chosen[rel] = value
    for name in ('README.md', '.gitignore', '.gitattributes', 'requirements.txt', 'requirements-tirex.txt', 'requirements-figures.txt'):
        add(ROOT / name, 'small', 'source')
    for name in ('src', 'scripts', 'configs', 'tests', 'docs', 'notebooks'):
        for p in (ROOT / name).rglob('*'):
            add(p, 'small', 'source')
    add(ROOT / 'data/README.md', 'small', 'source')
    for p in (ROOT / 'thesis_results').rglob('*'):
        role = 'discussion_figure' if 'experimental_results_analysis' in p.parts else 'final_table_or_figure'
        add(p, 'small', 'ecg_source' if 'source' in p.parts else role)
    for p in (ROOT / 'results').rglob('*'):
        if any(x in p.parts for x in ('embeddings_smoke', 'figures_smoke')):
            continue
        if p.suffix in ('.pt', '.pth', '.ckpt'):
            continue
        add(p, 'large' if p.suffix == '.npz' else 'small',
            'representation_array' if p.suffix == '.npz' else 'result_analysis')
    run_dirs = set()
    patterns = ('runs/phase2/*/*/test_metrics.json',
                'results/architecture_search/*/*/test_metrics.json',
                'runs/phase4/*_to_*/*/frac_*/seed_*/test_metrics.json',
                'runs/Phase 4.1/resnet1d_phase4/*_to_*/*/frac_*/seed_*/test_metrics.json',
                'runs/Phase 4.1/hybrids/*/*/test_metrics.json',
                'runs/Phase 4.1/balanced_class/*/*/test_metrics.json',
                'runs/Phase 4.1/tirex/heads/*/validation_metrics.json',
                'runs/Phase 4.1/tirex/evaluations/*/test_metrics.json')
    for pattern in patterns:
        run_dirs.update(p.parent for p in ROOT.glob(pattern))
    for directory in sorted(run_dirs):
        for p in directory.iterdir():
            if p.name == '.job.lock':
                continue
            if p.name == 'best.pt':
                add(p, 'large', 'best_checkpoint')
            elif p.name == 'last.pt':
                add(p, 'resume_only', 'last_checkpoint')
            else:
                # Architecture-search analyses were already classified above.
                add(p, 'small', 'result_analysis' if p.is_relative_to(ROOT / 'results') else 'run_evidence')
    for p in (ROOT / 'runs/Phase 4.1/phase3_zero_shot/resnet1d').glob('*'):
        add(p, 'small', 'run_evidence')
    for p in (ROOT / 'runs/phase4/splits').rglob('*'):
        add(p, 'small', 'split_provenance')
    for p in (ROOT / 'runs/Phase 4.1/tirex/embeddings').rglob('*'):
        add(p, 'large' if p.suffix == '.pt' else 'small',
            'tirex_embedding_chunk' if p.suffix == '.pt' else 'embedding_metadata')
    for p in (ROOT / 'logs').rglob('*'):
        add(p, 'small', 'historical_log')
    for name in ('metadata.csv', 'split_manifest.csv', 'processed/ecg_3_datasets/manifest.csv'):
        add(ROOT / 'data' / name, 'small', 'restricted_dataset_metadata')
    add(ROOT / 'data/signals.tar', 'external_dataset', 'restricted_signal_archive')
    return chosen


def validate_saved_results():
    # Call only pure builders, never their output-writing entry points.
    from scripts.build_thesis_results import table_frames
    import pandas as pd
    frames = table_frames()
    checks = []
    for name, current in frames.items():
        saved = pd.read_csv(ROOT / 'thesis_results/tables' / name)
        if name == 'master_results_long.csv':
            keys, columns = ['experiment_id', 'artifact_path', 'metric'], ['metric_value']
        elif name == 'adaptation_deltas.csv':
            keys = ['model', 'source_dataset', 'target_dataset']
            columns = [c for c in current if c.startswith(('macro_', 'micro_'))]
        else:
            keys = ['experiment_id', 'artifact_path']
            columns = [c for c in ('macro_f1', 'micro_f1', 'macro_auroc', 'macro_auprc') if c in current]
        a, b = current.set_index(keys).sort_index(), saved.set_index(keys).sort_index()
        if not a.index.equals(b.index) or a.index.has_duplicates:
            raise ValueError(f'Table identity mismatch: {name}')
        error = max((float((a[c] - b[c]).abs().max()) for c in columns), default=0)
        if error > 1e-12:
            raise ValueError(f'Metric mismatch: {name}, {error}')
        checks.append({'table': name, 'rows': len(current), 'maximum_metric_error': error})
    raw = frames['master_results_long.csv']['artifact_path'].nunique()
    if raw != 98:
        raise ValueError(f'Expected the audited 98 JSON artifacts, found {raw}')
    return {'raw_json_artifacts': int(raw), 'tables': checks,
            'artifact_paths': sorted(frames['master_results_long.csv']['artifact_path'].unique().tolist())}



def verifier_result_checks():
    """Archive-only receivers need not have extracted the canonical JSONs yet."""
    initial = json.loads((OUT / 'initial_validation.json').read_text(encoding='utf-8'))
    saved = initial.get('saved_results', {})
    expected = saved.get('artifact_paths', [])
    missing = [p for p in expected if not (ROOT / p).is_file()]
    if missing:
        return saved, {'performed_on_local_jsons': False, 'missing_local_json_count': len(missing),
                       'basis': 'sender numerical validation plus independently verified archive member hashes; restore first to rerun numerical checks'}
    return validate_saved_results(), {'performed_on_local_jsons': True, 'missing_local_json_count': 0}


def validate_source():
    files = [p for name in ('src', 'scripts', 'tests', 'docs', 'thesis_results')
             for p in (ROOT / name).rglob('*.py') if '__pycache__' not in p.parts]
    for p in files:
        ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
    imported = []
    for name in ('src.models', 'src.training.train', 'src.training.phase4',
                 'src.training.tirex_zero_shot', 'scripts.build_thesis_results',
                 'scripts.prepare_submission', 'scripts.restore_submission'):
        importlib.import_module(name)
        imported.append(name)
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    references = sorted(set(re.findall(r'(?:scripts|src|configs)/[A-Za-z0-9_./-]+\.(?:py|yaml|sh|slurm)', readme)))
    missing = [name for name in references if not (ROOT / name).is_file()]
    if missing:
        raise ValueError(f'Broken README file references: {missing}')
    test = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover',
                           '-s', 'tests', '-p', 'test_submission_packaging.py', '-v'],
                          cwd=ROOT, capture_output=True, text=True)
    if test.returncode:
        raise ValueError('Focused packaging safety tests failed: ' + test.stderr)
    return {'python_files_parsed': len(files), 'safe_core_imports': imported,
            'focused_packaging_tests': {'returncode': test.returncode,
                'passed': int(re.search(r'Ran (\d+) tests?', test.stderr).group(1))},
            'readme_file_references_checked': references, 'missing_readme_files': missing,
            'not_run': ['training', 'inference', 'HPC jobs', 'output-writing analysis entry points']}


def checkpoint_rows(records):
    rows = []
    for r in records:
        if r['role'] not in ('best_checkpoint', 'last_checkpoint'):
            continue
        p = ROOT / r['path']
        result = p.parent / 'test_metrics.json'
        head = p.parent / 'config.json'
        d = json.loads(result.read_text()) if result.is_file() else (json.loads(head.read_text()) if head.is_file() else {})
        historical = str(d.get('pretrained_checkpoint', ''))
        local = historical.replace('\\', '/').split('/thesis/', 1)[-1]
        rows.append({'path': r['path'], 'sha256': r['sha256'], 'bytes': r['bytes'],
                     'tier': r['tier'], 'role': r['role'], 'model': d.get('model', 'tirex_linear_head'),
                     'source_dataset': d.get('source_dataset', d.get('dataset', '')),
                     'target_dataset': d.get('target_dataset', d.get('dataset', '')),
                     'target_fraction': d.get('target_fraction', ''),
                     'best_epoch_in_result': d.get('best_epoch', ''),
                     'historical_pretrained_checkpoint': historical,
                     'local_pretrained_checkpoint': local if local and (ROOT / local).is_file() else '',
                     'result_or_config': (result if result.is_file() else head).relative_to(ROOT).as_posix()})
    return rows


class DigestReader:
    def __init__(self, f):
        self.f, self.digest, self.count = f, hashlib.sha256(), 0
    def read(self, size=-1):
        data = self.f.read(size)
        self.digest.update(data)
        self.count += len(data)
        return data


class DigestWriter:
    def __init__(self, f):
        self.f, self.digest = f, hashlib.sha256()
    def write(self, data):
        n = self.f.write(data)
        if n != len(data):
            raise OSError('Short archive write')
        self.digest.update(data)
        return n
    def flush(self):
        self.f.flush()


def metadata_entries():
    names = [f'submission/{name}' for name in METADATA]
    return names + ['submission/METADATA_SHA256SUMS']


def archive(tier, records):
    target = OUT / 'archives' / ('lightweight_evidence.tar.gz' if tier == 'small' else 'large_evidence.tar')
    partial = target.with_name(target.name + '.partial')
    if target.exists() or partial.exists():
        raise FileExistsError(f'Refusing to replace an existing archive: {target}')
    chosen = [r for r in records if r['tier'] == tier]
    expected = {r['path']: r for r in chosen}
    for name in metadata_entries():
        p = ROOT / name
        expected[name] = {'path': name, 'bytes': p.stat().st_size, 'sha256': sha256(p)}
    payload_bytes = sum(int(r['bytes']) for r in expected.values())
    if shutil.disk_usage(OUT).free < payload_bytes + 2 * 1024**3:
        raise OSError('Insufficient free space plus 2 GiB safety margin; originals untouched')
    print(f'Creating {target.name}: {len(chosen)} selected originals; {payload_bytes / 1024**3:.2f} GiB', flush=True)
    with partial.open('xb') as raw:
        writer = DigestWriter(raw)
        with tarfile.open(fileobj=writer, mode='w|gz' if tier == 'small' else 'w|') as tar:
            total = 0
            for i, (name, r) in enumerate(sorted(expected.items()), 1):
                p = ROOT / name
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = int(r['bytes']), 0o644, 0
                with p.open('rb') as f:
                    reader = DigestReader(f)
                    tar.addfile(info, reader)
                    if reader.count != info.size or reader.digest.hexdigest() != r['sha256']:
                        raise ValueError(f'Input changed during packaging: {name}')
                total += info.size
                if i % 40 == 0:
                    print(f'  {target.name}: {i}/{len(expected)}, {total / 1024**3:.2f} GiB', flush=True)
        writer.flush()
        digest = writer.digest.hexdigest()
    partial.rename(target)
    return {'path': target.relative_to(ROOT).as_posix(), 'tier': tier,
            'bytes': target.stat().st_size, 'sha256': digest,
            'original_files': len(chosen), 'metadata_files': len(metadata_entries())}


def build():
    if OUT.exists():
        raise FileExistsError('submission/ already exists; use verify or a separate checkout, never overwrite a package')
    OUT.mkdir()
    (OUT / 'archives').mkdir()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    result_check = validate_saved_results()
    source_check = validate_source()
    untracked = git('ls-files', '--others', '--exclude-standard', '-z').split('\0')
    review = []
    for name in sorted(n for n in untracked if n and not n.startswith('submission/')):
        restricted = name.startswith('thesis_results/figures/ecg_waveform/source/')
        review.append({'path': name, 'decision': 'evidence_archive_only' if restricted else 'lightweight_source_or_derived_asset',
                       'reason': 'original ECG data; do not add to Git' if restricted else 'scientific source, audit record, table or labelled figure'})
    for name in ('thesis_results/figures/ecg_waveform/source/JS00097.hea',
                 'thesis_results/figures/ecg_waveform/source/JS00097.mat'):
        if (ROOT / name).is_file() and name not in {r['path'] for r in review}:
            review.append({'path': name, 'decision': 'evidence_archive_only',
                           'reason': 'original ECG data; explicitly ignored, do not add to Git'})
    selection = selected_files()
    missing = set(result_check['artifact_paths']) - set(selection)
    if missing:
        raise ValueError(f'Canonical result JSONs missing from selection: {sorted(missing)}')
    records = []
    for i, (name, (tier, role)) in enumerate(sorted(selection.items()), 1):
        p = ROOT / name
        before = p.stat()
        digest = sha256(p)
        after = p.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'File changed while hashing: {name}')
        records.append({'path': name, 'tier': tier, 'role': role, 'bytes': before.st_size,
                        'mtime_ns': before.st_mtime_ns, 'sha256': digest})
        if i % 100 == 0:
            print(f'Hashed {i}/{len(selection)} original files', flush=True)
    write_csv('inventory.csv', records, ['path', 'tier', 'role', 'bytes', 'mtime_ns', 'sha256'])
    (OUT / 'SHA256SUMS').write_text(''.join(f"{r['sha256']}  {r['path']}\n" for r in records), encoding='utf-8')
    checkpoints = checkpoint_rows(records)
    write_csv('checkpoint_index.csv', checkpoints, list(checkpoints[0]))
    write_csv('source_review.csv', review, ['path', 'decision', 'reason'])
    summary = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
               'base_commit_before_submission_changes': git('rev-parse', 'HEAD'),
               'source_revision_note': 'working tree captured by file SHA-256; base commit is not a historical run commit',
               'counts_by_tier': dict(Counter(r['tier'] for r in records)),
               'bytes_by_tier': {tier: sum(r['bytes'] for r in records if r['tier'] == tier) for tier in sorted({r['tier'] for r in records})},
               'checkpoint_files_indexed': len(checkpoints),
               'excluded_from_package': ['.git/', '.venv/', 'caches', 'backups/', 'pilot/smoke runs', 'old compact archive', '.job.lock files'],
               'transfer_separately': {'resume_only': 'last.pt files remain in place; use inventory for optional exact-resume transfer',
                                       'external_dataset': 'data/signals.tar remains in place; obtain through authorized dataset channel'},
               'no_historical_metadata_invented': True}
    write_json('inventory_summary.json', summary)
    versions = {}
    for name in ('torch', 'numpy', 'pandas', 'matplotlib', 'scikit-learn', 'PyYAML', 'wfdb', 'tirex-ts'):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    write_json('environment_observed.json', {'purpose': 'submission validation environment, NOT the historical HPC environment',
                                            'python': sys.version, 'packages': versions})
    write_json('initial_validation.json', {'saved_results': result_check, 'source': source_check,
                                          'historical_limitations': 'See docs/SUBMISSION.md; seeds/revisions/commands are not reconstructed'})
    (OUT / 'METADATA_SHA256SUMS').write_text(''.join(f'{sha256(OUT / name)}  submission/{name}\n' for name in METADATA), encoding='utf-8')
    archives = [archive(tier, records) for tier in ('small', 'large')]
    for r in records:
        st = (ROOT / r['path']).stat()
        if st.st_size != r['bytes'] or st.st_mtime_ns != r['mtime_ns']:
            raise ValueError(f'Original artifact changed during preparation: {r["path"]}')
    write_json('archive_index.json', {'archives': archives})
    print('Archives created; run verify --originals before submission.', flush=True)


def load_inventory():
    with (OUT / 'inventory.csv').open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def verify(originals=False):
    records = load_inventory()
    metadata_hashes = {}
    for line in (OUT / 'METADATA_SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Metadata checksum mismatch: {name}')
        metadata_hashes[name] = digest
    metadata_hashes['submission/METADATA_SHA256SUMS'] = sha256(OUT / 'METADATA_SHA256SUMS')
    inventory_hashes = {r['path']: r['sha256'] for r in records}
    expected_sums = ''.join(f"{r['sha256']}  {r['path']}\n" for r in records)
    if (OUT / 'SHA256SUMS').read_text(encoding='utf-8') != expected_sums:
        raise ValueError('SHA256SUMS differs from inventory')
    results = []
    for a in json.loads((OUT / 'archive_index.json').read_text())['archives']:
        expected = {r['path'] for r in records if r['tier'] == a['tier']} | set(metadata_hashes)
        seen = set()
        with (ROOT / a['path']).open('rb') as raw:
            reader = DigestReader(raw)
            with tarfile.open(fileobj=reader, mode='r|*') as tar:
                for i, member in enumerate(tar, 1):
                    if not member.isfile() or member.name not in expected or member.name in seen:
                        raise ValueError(f'Unexpected or duplicate archive member: {member.name}')
                    source = tar.extractfile(member)
                    h = hashlib.sha256()
                    for block in iter(lambda: source.read(BLOCK), b''):
                        h.update(block)
                    if h.hexdigest() != (metadata_hashes.get(member.name) or inventory_hashes[member.name]):
                        raise ValueError(f'Archived content checksum mismatch: {member.name}')
                    seen.add(member.name)
                    if i % 80 == 0:
                        print(f'Verified {i} entries of {a["path"]}', flush=True)
            while reader.read(BLOCK):
                pass
            if reader.digest.hexdigest() != a['sha256']:
                raise ValueError(f'Archive SHA-256 mismatch: {a["path"]}')
        if seen != expected:
            raise ValueError(f'Missing archive entries: {expected - seen}')
        results.append({'archive': a['path'], 'entries_verified': len(seen), 'sha256_verified': True})
    if originals:
        for i, r in enumerate(records, 1):
            p = ROOT / r['path']
            if not p.is_file() or p.stat().st_size != int(r['bytes']) or sha256(p) != r['sha256']:
                raise ValueError(f'Original missing or changed: {r["path"]}')
            if i % 100 == 0:
                print(f'Reverified {i}/{len(records)} originals', flush=True)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    result_check, numeric_scope = verifier_result_checks()
    source_check = validate_source()
    report = {'status': 'PASS_WITH_DOCUMENTED_LIMITATIONS', 'archives': results,
              'individual_archived_sha256_verified': True, 'originals_rehashed': originals,
              'original_files_preserved': bool(originals), 'original_count': len(records),
              'saved_results': result_check, 'numeric_validation_scope': numeric_scope, 'source': source_check,
              'remaining_limitations': ['unknown Phase 2/hybrid seeds', 'baseline epoch/configuration differences',
                  'one missing Mamba submission provenance pair', 'unavailable upstream harmonization/split/resampling protocol',
                  'person-level split independence unverified', 'unequal comparison training budgets',
                  'unpinned historical TiRex backbone revision', 'historical environment and code commits not fully recorded',
                  'no GPU retraining, full inference, or historical numerical reproduction performed']}
    write_json('validation_report.json', report)
    note = ('# Submission validation\n\nStatus: PASS with documented historical limitations.\n\n'
            f'- {len(records)} original files inventoried; full original SHA-256 verification: {originals}.\n'
            '- Both archives and every archived member passed SHA-256 verification.\n'
            f'- Numerical validation on local JSONs rerun: {numeric_scope["performed_on_local_jsons"]}; sender check covers nine tables and 98 JSONs within 1e-12.\n'
            '- Python syntax, selected core imports, and README script/configuration references passed.\n'
            '- No training, inference, package installation, or scientific-artifact writes.\n\n'
            'See validation_report.json for exact checks and docs/SUBMISSION.md for unresolved limitations.\n'
            'This report does not claim recovery of missing historical provenance.\n')
    (OUT / 'VALIDATION_REPORT.md').write_text(note, encoding='utf-8')
    extras = list(METADATA) + ['METADATA_SHA256SUMS', 'archive_index.json', 'validation_report.json', 'VALIDATION_REPORT.md']
    lines = [f'{sha256(OUT / name)}  submission/{name}\n' for name in extras]
    lines += [f'{a["sha256"]}  {a["path"]}\n' for a in json.loads((OUT / 'archive_index.json').read_text())['archives']]
    (OUT / 'PACKAGE_SHA256SUMS').write_text(''.join(lines), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'original_files_verified': len(records) if originals else None,
                      'raw_json_artifacts': 98, 'archives': results}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'verify'))
    parser.add_argument('--originals', action='store_true', help='Rehash every inventoried original, including external datasets and resume checkpoints')
    args = parser.parse_args()
    if args.action == 'build':
        build()
    else:
        verify(args.originals)


if __name__ == '__main__':
    main()
