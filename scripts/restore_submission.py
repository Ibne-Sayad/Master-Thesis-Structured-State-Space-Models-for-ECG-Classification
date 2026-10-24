"""Restore selected evidence into a NEW directory; never overwrite existing files."""
from pathlib import Path, PurePosixPath
import argparse
import csv
import hashlib
import json
import shutil
import tarfile
if __package__:
    from .prepare_submission import DigestReader, sha256
else:
    from prepare_submission import DigestReader, sha256


def safe_member(destination, name):
    member = PurePosixPath(name)
    if member.is_absolute() or '..' in member.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe archive member: {name}')
    target = destination.joinpath(*member.parts)
    if not target.resolve().is_relative_to(destination.resolve()):
        raise ValueError(f'Archive member escapes destination: {name}')
    return target


def restore(package, destination):
    package, destination = package.resolve(), destination.resolve()
    if destination.exists():
        raise FileExistsError('Destination must not exist; original evidence is never overwritten')
    with (package / 'inventory.csv').open(encoding='utf-8', newline='') as f:
        hashes = {r['path']: r['sha256'] for r in csv.DictReader(f)}
    for line in (package / 'METADATA_SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if sha256(safe_member(package.parent, name)) != digest:
            raise ValueError(f'Metadata checksum mismatch: {name}')
        hashes[name] = digest
    hashes['submission/METADATA_SHA256SUMS'] = sha256(package / 'METADATA_SHA256SUMS')
    archives = json.loads((package / 'archive_index.json').read_text())['archives']
    destination.mkdir(parents=True)
    for archive in archives:
        source = safe_member(package.parent, archive['path']).resolve()
        if not source.is_relative_to(package):
            raise ValueError('Archive path is outside the received package')
        seen = set()
        with source.open('rb') as f:
            reader = DigestReader(f)
            with tarfile.open(fileobj=reader, mode='r|*') as tar:
                for i, member in enumerate(tar, 1):
                    if not member.isfile() or member.name not in hashes or member.name in seen:
                        raise ValueError(f'Unexpected archive entry: {member.name}')
                    seen.add(member.name)
                    target = safe_member(destination, member.name)
                    data = tar.extractfile(member)
                    h = hashlib.sha256()
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Only identical metadata shared by the two archives may repeat.
                    if target.exists():
                        if not member.name.startswith('submission/') or sha256(target) != hashes[member.name]:
                            raise FileExistsError(f'Refusing to overwrite: {target}')
                        for block in iter(lambda: data.read(8 * 1024 * 1024), b''):
                            h.update(block)
                    else:
                        with target.open('xb') as output:
                            for block in iter(lambda: data.read(8 * 1024 * 1024), b''):
                                h.update(block)
                                output.write(block)
                    if h.hexdigest() != hashes[member.name]:
                        raise ValueError(f'Extracted file checksum mismatch: {member.name}')
                    if i % 80 == 0:
                        print(f'Restored {i} files from {source.name}', flush=True)
            while reader.read(8 * 1024 * 1024):
                pass
            if reader.digest.hexdigest() != archive['sha256']:
                raise ValueError(f'Archive checksum mismatch: {source}')
    # Copy the lightweight external validation/index files; never copy archives again.
    for p in package.iterdir():
        if p.is_file():
            target = destination / 'submission' / p.name
            if target.exists():
                if sha256(target) != sha256(p):
                    raise FileExistsError(f'Conflicting package metadata: {target}')
            else:
                shutil.copyfile(p, target)
    print(f'Restored verified selected evidence to {destination}.')
    print('The signal archive and last.pt resume checkpoints remain separate, indexed transfers.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir', type=Path, default=Path('submission'))
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    restore(args.package_dir, args.destination)


if __name__ == '__main__':
    main()
