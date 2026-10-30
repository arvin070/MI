"""Stage existing local assets and an explicit iOS-only calibration adaptation."""
import ast
import hashlib
import math
import numpy as np
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

IOS = ROOT / 'ios'
INPUTS = IOS / 'inputs'
REGION_ID = 'uk_iovnbd_corridor'
OUT = IOS / 'MI/Resources/Navigation'


def source_assets():
    manifest = json.loads((INPUTS / 'manifest.json').read_text())
    required = (
        'runtime/model.onnx', 'runtime/normaliser.json', 'runtime/gate.json',
        f'mapstore/regions/{REGION_ID}/graph.npz',
        f'mapstore/regions/{REGION_ID}/roads.npz',
        f'mapstore/regions/{REGION_ID}/region.json',
    )
    for relative in required:
        expected = manifest.get(relative)
        path = (INPUTS / relative).resolve()
        if not expected or not path.is_relative_to(INPUTS.resolve()) or not path.is_file():
            raise FileNotFoundError(f'missing iOS source asset or checksum: {relative}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'iOS source asset checksum mismatch: {relative}')
    return {name: INPUTS / name for name in required}


def stage():
    paths = source_assets()
    OUT.mkdir(parents=True, exist_ok=True)
    py = OUT / 'app'
    for package in ('system', 'fusion', 'navigation', 'maps', 'trips', 'deploy', 'data'):
        dest = py / package
        if dest.exists(): shutil.rmtree(dest)
        dest.mkdir(parents=True)
        for source in (ROOT / package).glob('*.py'):
            shutil.copy2(source, dest / source.name)
    for source in (IOS / 'Python').glob('*.py'):
        shutil.copy2(source, py / source.name)
    preprocessing = py / 'data/preprocessing.py'
    source = preprocessing.read_text()
    lines = source.splitlines(keepends=True)
    edits = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import) and any(a.name == 'pandas' for a in node.names):
            edits.append((node.lineno-1, node.end_lineno, []))
        if isinstance(node, ast.FunctionDef) and node.name == 'detect_stationary':
            edits.append((node.lineno-1, node.end_lineno, [
                'from mi_ios_calibration import detect_stationary\n']))
        if isinstance(node, ast.FunctionDef) and node.name in ('_ewm_mean', '_ewm_std'):
            # These research-only routines are not on the streaming path.
            body_start = node.body[0].lineno-1
            edits.append((body_start, body_start, ['    import pandas as pd  # research-only, not bundled on iOS\n']))
    for start, end, replacement in sorted(edits, reverse=True):
        lines[start:end] = replacement
    preprocessing.write_text('# iOS staging adaptation: see Python/mi_ios_calibration.py\n'+''.join(lines))
    runtime = OUT / 'runtime'
    runtime.mkdir(exist_ok=True)
    for key, name in (('runtime/model.onnx', 'model.onnx'),
                      ('runtime/normaliser.json', 'normaliser.json'),
                      ('runtime/gate.json', 'gate.json')):
        shutil.copy2(paths[key], runtime / name)
    region = INPUTS / 'mapstore/regions' / REGION_ID
    dest = runtime / 'mapstore/regions' / REGION_ID
    if dest.exists(): shutil.rmtree(dest)
    if region.is_dir(): shutil.copytree(region, dest)
    replay = OUT / 'replay'
    replay.mkdir(exist_ok=True)
    shutil.copy2(ROOT / 'frontend/data/live.json', replay / 'live.json')
    # Native destination search indexes actual road names/coordinates, not an
    # internet geocoder or fabricated places. Spatially distributed entries.
    from maps.road_network import RoadNetwork
    if region.is_dir():
        net = RoadNetwork.load(region / 'roads.npz')
        entries, seen = [], set()
        for i in range(net.n_segments):
            way = int(net.a['way_index'][i])
            name = net.names[way]
            if not name or name in seen: continue
            seen.add(name)
            entries.append(dict(name=name, latitude=float(net.a['lat1'][i]), longitude=float(net.a['lon1'][i])))
        (OUT / 'places.json').write_text(json.dumps(entries, separators=(',', ':')))
        chunks = OUT / 'roads'
        if chunks.exists(): shutil.rmtree(chunks)
        chunks.mkdir()
        # Pure display representation of the same segment endpoints. Routing
        # continues to read the original graph and roads.npz without changes.
        cells = {}
        geometry = np.column_stack([net.a[k] for k in ('lat1','lon1','lat2','lon2')]).astype('<f8')
        size = .02
        for i, (a,b,c,d) in enumerate(geometry):
            for y in range(math.floor(min(a,c)/size), math.floor(max(a,c)/size)+1):
                for x in range(math.floor(min(b,d)/size), math.floor(max(b,d)/size)+1):
                    cells.setdefault((y,x), []).append(i)
        for (y,x), ids in cells.items():
            (chunks / f'{y}_{x}.bin').write_bytes(geometry[ids].tobytes())
        region_info = json.loads((region / 'region.json').read_text())
        (OUT / 'mapmeta.json').write_text(json.dumps(dict(cell_degrees=size,
            region_id=REGION_ID, extent=region_info['extent'], chunks=len(cells))))
    else:
        (OUT / 'places.json').write_text('[]')
    manifest = {str(p.relative_to(runtime)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in runtime.rglob('*') if p.is_file() and p.name != 'assets.json'}
    (runtime / 'assets.json').write_text(json.dumps(manifest, indent=2))
    bundle_manifest = {}
    for path in sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'bundle-manifest.json'):
        data = path.read_bytes()
        bundle_manifest[str(path.relative_to(OUT))] = dict(
            size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    (OUT / 'bundle-manifest.json').write_text(json.dumps(bundle_manifest, indent=2))
    print('Staged unchanged model, gate, normaliser, local roads, Python and recorded replay:', OUT)

if __name__ == '__main__': stage()
