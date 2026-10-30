"""Build-time downloads only: CPython iOS support and matching iOS NumPy wheels."""
from pathlib import Path
import hashlib
import json
import tarfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'Vendor'
BASE = 'https://pypi.anaconda.org/beeware/simple/numpy/1.26.2/'
SHA256 = {
    'python-support.tar.gz': 'd06acf2a9c7964a8689566353a0e707402eff822037de5e29ba0e16040f7047d',
    'numpy-1.26.2-cp313-cp313-ios_13_0_arm64_iphoneos.whl': '070f7f1133d18e716c837733b60c7dc8a540e19caa22cb6b33ba5d629e087230',
    'numpy-1.26.2-cp313-cp313-ios_13_0_arm64_iphonesimulator.whl': 'd7c561e4c4942567ae3727b4ed9c79c79965549e103368b1074a145fc9094934',
    'numpy-1.26.2-cp313-cp313-ios_13_0_x86_64_iphonesimulator.whl': 'dc2220b3d34020edcc1405b940881621174deb2404c1b760f9041093d3f77abe',
}


def download(url, path, expected):
    if not path.exists():
        tmp = path.with_suffix(path.suffix+'.partial')
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        path.unlink(missing_ok=True)
        raise ValueError(f'SHA-256 mismatch for {path.name}: expected {expected}, got {actual}')
    return actual


def prepare():
    VENDOR.mkdir(exist_ok=True)
    records = {}
    url = 'https://github.com/beeware/Python-Apple-support/releases/download/3.13-b18/Python-3.13-iOS-support.b18.tar.gz'
    archive = VENDOR / 'python-support.tar.gz'
    records[url] = download(url, archive, SHA256[archive.name])
    if not (VENDOR / 'Python.xcframework').is_dir():
        with tarfile.open(archive) as tar: tar.extractall(VENDOR, filter='data')
    for abi in ('arm64_iphoneos', 'arm64_iphonesimulator', 'x86_64_iphonesimulator'):
        name = 'numpy-1.26.2-cp313-cp313-ios_13_0_'+abi+'.whl'
        wheel = VENDOR / name
        records[BASE+name] = download(BASE+name, wheel, SHA256[name])
        dest = VENDOR / 'site-packages' / abi
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(wheel) as z:
            for info in z.infolist():
                path = (dest / info.filename).resolve()
                if not path.is_relative_to(dest.resolve()): raise ValueError('Unsafe wheel member')
            z.extractall(dest)
    (VENDOR / 'downloads.json').write_text(json.dumps(records, indent=2))
    print('iOS CPython and NumPy device/simulator payloads staged. Xcode signing still required.')

if __name__ == '__main__': prepare()
