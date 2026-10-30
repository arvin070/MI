"""Check the staged app bundle resources and their generated SHA-256 manifest."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / 'MI/Resources/Navigation'
REGION = 'uk_iovnbd_corridor'


def verify():
    manifest_path = RESOURCES / 'bundle-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest.items():
        path = RESOURCES / relative
        if not path.resolve().is_relative_to(RESOURCES.resolve()) or not path.is_file():
            raise SystemExit(f'Missing staged resource: {relative}')
        data = path.read_bytes()
        if len(data) != expected['size_bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
            raise SystemExit(f'Staged resource checksum mismatch: {relative}')

    required = (
        'app/mi_ios_runtime.py', 'app/mi_ios_calibration.py',
        'app/system/android_runtime.py', 'app/fusion/pipeline.py',
        'app/navigation/session.py', 'app/trips/store.py',
        'runtime/model.onnx', 'runtime/normaliser.json', 'runtime/gate.json',
        f'runtime/mapstore/regions/{REGION}/graph.npz',
        f'runtime/mapstore/regions/{REGION}/roads.npz',
        f'runtime/mapstore/regions/{REGION}/region.json',
        'replay/live.json', 'mapmeta.json', 'places.json',
    )
    missing = [name for name in required if name not in manifest]
    if missing:
        raise SystemExit('Required bundle entries missing: ' + ', '.join(missing))
    meta = json.loads((RESOURCES / 'mapmeta.json').read_text())
    chunk_count = sum(1 for _ in (RESOURCES / 'roads').glob('*.bin'))
    if meta.get('region_id') != REGION or chunk_count != meta.get('chunks'):
        raise SystemExit(f'Offline map chunk inventory differs from {REGION} metadata')
    print(f'Verified {len(manifest)} staged resources and {chunk_count} offline road chunks.')


if __name__ == '__main__':
    verify()
