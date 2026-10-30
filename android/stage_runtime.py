"""Stage only runtime code, frozen artifacts, and one local routing region."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'android/staged'

def stage():
    from system.build import frozen_paths, DEFAULT_REGION, MAP_STORE
    paths = frozen_paths()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    manifest = (ROOT / 'android/app/src/main/AndroidManifest.xml').read_text()
    (OUT / 'AndroidManifest.xml').write_text(manifest.replace('    package="com.offlinedrive.console"', ''))
    py = OUT / 'python'
    for package in ('system', 'fusion', 'navigation', 'maps', 'trips', 'deploy', 'data'):
        for source in (ROOT / package).glob('*.py'):
            target = py / package / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    assets = OUT / 'assets'
    shutil.copytree(ROOT / 'frontend', assets, ignore=shutil.ignore_patterns('sw.js', 'README.md'))
    runtime = assets / 'runtime'
    runtime.mkdir()
    for key, name in (('onnx', 'model.onnx'), ('normaliser', 'normaliser.json'), ('gate', 'gate.json')):
        shutil.copy2(paths[key], runtime / name)
    region = MAP_STORE / 'regions' / DEFAULT_REGION
    if region.is_dir():
        shutil.copytree(region, runtime / 'mapstore/regions' / DEFAULT_REGION)
    manifest = {str(p.relative_to(runtime)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(runtime.rglob('*')) if p.is_file()}
    (runtime / 'assets.json').write_text(json.dumps(manifest, indent=2))
    print(f'Staged runtime and {DEFAULT_REGION if region.is_dir() else "no map region"} in {OUT}')

if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT))
    stage()
