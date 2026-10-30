"""Xcode build phase: install target-specific Python and sign native extensions.

Implements CPython's iOS .fwork layout. Never accepts desktop/Android wheels.
Only runs under Xcode on macOS; no interpreter or dependency downloads here.
"""
import os
import plistlib
import shutil
import subprocess
from pathlib import Path


def run(*args):
    return subprocess.check_output(args, text=True)


def package():
    project = Path(os.environ['PROJECT_DIR'])
    bundle = Path(os.environ['TARGET_BUILD_DIR']) / os.environ['WRAPPER_NAME']
    simulator = os.environ.get('PLATFORM_NAME') == 'iphonesimulator'
    archs = os.environ['ARCHS'].split()
    if len(archs) != 1:
        raise SystemExit('Build one simulator architecture at a time; use ONLY_ACTIVE_ARCH=YES.')
    arch = archs[0]
    abi = arch + ('_iphonesimulator' if simulator else '_iphoneos')
    slice_name = 'ios-arm64_x86_64-simulator' if simulator else 'ios-arm64'
    support = project / 'Vendor/Python.xcframework'
    stdlib = support / 'lib'
    platformlib = support / slice_name / ('lib-'+arch)
    packages = project / 'Vendor/site-packages' / abi
    if not stdlib.is_dir() or not platformlib.is_dir() or not (packages / 'numpy').is_dir():
        raise SystemExit(f'Missing iOS runtime payload for {abi}; run scripts/prepare_runtime.py.')
    ignored = shutil.ignore_patterns('__pycache__', 'tests', 'test', '*_tests*', '*_test*', '*.pyc', '*.dist-info', 'bin')
    for source, dest in ((stdlib,bundle/'python/lib'),(packages,bundle/'site-packages')):
        if dest.exists(): shutil.rmtree(dest)
        shutil.copytree(source,dest,ignore=ignored)
    shutil.copytree(platformlib,bundle/'python/lib',dirs_exist_ok=True,ignore=ignored)
    frameworks = bundle / 'Frameworks'
    frameworks.mkdir(parents=True,exist_ok=True)
    moves = {}
    # Framework names are rooted in the module's import path. Vendor dylibs get
    # distinct names and are relinked below before signing.
    for root in (bundle/'python/lib/python3.13/lib-dynload',bundle/'site-packages'):
        binaries = sorted([p for p in root.rglob('*') if p.suffix in ('.so','.dylib')])
        for original in binaries:
            relative = original.relative_to(root)
            name = '.'.join(relative.parts[:-1]+(relative.name.split('.')[0] or 'vendor',))
            if original.suffix == '.dylib': name = 'vendor.'+str(relative).replace('/','.').replace('.dylib','').replace('..','.')
            folder = frameworks / (name+'.framework')
            if folder.exists(): shutil.rmtree(folder)
            folder.mkdir()
            binary = folder/name
            shutil.copy2(original,binary)
            # Universal standard library extensions are thinned for the build.
            architectures = run('xcrun','lipo','-archs',str(binary)).strip().split()
            if arch not in architectures: raise RuntimeError(f'Wrong native architecture: {original}')
            if len(architectures)>1:
                run('xcrun','lipo',str(binary),'-thin',arch,'-output',str(binary)+'.thin')
                Path(str(binary)+'.thin').replace(binary)
            info = dict(CFBundleExecutable=name,CFBundleIdentifier='com.offlinedrive.python.'+name.replace('_','-'),
                CFBundlePackageType='FMWK',CFBundleVersion='1',CFBundleShortVersionString='1.0',
                MinimumOSVersion='17.0',CFBundleSupportedPlatforms=['iPhoneSimulator' if simulator else 'iPhoneOS'])
            (folder/'Info.plist').write_bytes(plistlib.dumps(info))
            moves[original.resolve()] = binary
    # Rewrite relative Mach-O dependencies before moving their original paths.
    for original,binary in moves.items():
        # CPython .so modules are Mach-O bundles, not dylibs; install IDs are
        # valid only for the vendored dylibs. Their imports resolve via .fwork.
        if original.suffix == '.dylib':
            run('xcrun','install_name_tool','-id','@rpath/'+binary.parent.name+'/'+binary.name,str(binary))
        for line in run('xcrun','otool','-L',str(binary)).splitlines()[1:]:
            dep = line.strip().split(' (')[0]
            candidate = None
            if dep.startswith('@loader_path/'):
                candidate = (original.parent/dep[len('@loader_path/'):]).resolve()
            elif dep.startswith('@rpath/'):
                suffix = dep[len('@rpath/'):]
                hits = [p for p in moves if p.name == Path(suffix).name]
                if len(hits)==1: candidate=hits[0]
            elif dep.startswith('/'):
                candidate=Path(dep)
            if candidate in moves:
                target=moves[candidate]
                run('xcrun','install_name_tool','-change',dep,'@rpath/'+target.parent.name+'/'+target.name,str(binary))
        if original.suffix == '.so':
            marker = original.with_suffix('.fwork')
            marker.write_text(str(binary.relative_to(bundle))+'\n')
            (binary.parent/(binary.name+'.origin')).write_text(str(marker.relative_to(bundle))+'\n')
        original.unlink()
    identity = os.environ.get('EXPANDED_CODE_SIGN_IDENTITY') or '-'
    for binary in moves.values():
        run('/usr/bin/codesign','--force','--sign',identity,'--timestamp=none',str(binary.parent))
    print(f'Packaged CPython and NumPy for {abi}; {len(moves)} extension/support frameworks.')

if __name__ == '__main__': package()
