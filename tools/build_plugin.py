#!/usr/bin/env python3
"""Build ImmersiveWalk.dll with MSVC (under Wine on Linux) and package it.

  tools/build_plugin.py            compile and link build/win/ImmersiveWalk.dll
  tools/build_plugin.py package    also write dist/ImmersiveWalk-<version>.zip

IW_DEPS points at a directory holding `commonlib/{prebuilt,support,fmt,msvc}`
and `dml/` (the onnxruntime DirectML and DirectML NuGet packages). The package
needs the patched model at models/motionbricks_soma.onnx (tools/patch_onnx_dml.py).
"""
import concurrent.futures
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEPS = Path(os.environ.get('IW_DEPS', ROOT / 'deps')).resolve()
BASE = DEPS / 'commonlib'
BUNDLE, SUPPORT, FMT = (BASE / name for name in ('prebuilt', 'support', 'fmt'))
ORT = DEPS / 'dml/microsoft.ml.onnxruntime.directml'
DML = DEPS / 'dml/microsoft.ai.directml/bin/x64-win/DirectML.dll'
BUILD = ROOT / 'build/win'
NAME = 'ImmersiveWalk'
SOURCES = sorted((ROOT / 'src').rglob('*.cc'))
LIBRARIES = ['CommonLibSSE.lib', 'openvr_api.lib', 'spdlog.lib', 'DirectXTK.lib',
             'advapi32.lib', 'bcrypt.lib', 'D3D11.lib', 'd3dcompiler.lib', 'dbghelp.lib',
             'DXGI.lib', 'delayimp.lib', 'ole32.lib', 'version.lib', 'user32.lib', 'shell32.lib', 'uuid.lib']
MODEL_FILES = ['motionbricks_soma.onnx']


def win(path):
    return 'Z:' + str(path).replace('/', '\\')


def compiler(tool, args):
    env = dict(os.environ)
    if os.name == 'nt':
        command = [tool, *args]
    else:
        root = Path(os.environ.get('IW_MSVC_ROOT', BASE / 'msvc')).resolve()
        vc = root / 'VC/Tools/MSVC/14.51.36231'
        sdk = root / 'Windows Kits/10'
        sdk_version = '10.0.26100.0'
        env.update(WINEPREFIX=str(Path(os.environ.get('IW_BUILD_WINEPREFIX', ROOT / 'build/msvc-wine')).resolve()),
                   WINEDEBUG='-all', WINEDLLOVERRIDES='vcruntime140=n;vcruntime140_1=n')
        env['WINEPATH'] = win(vc / 'bin/Hostx64/x64')
        env['INCLUDE'] = ';'.join(win(p) for p in [vc / 'include', *[
            sdk / 'Include' / sdk_version / name for name in ('shared', 'ucrt', 'um', 'winrt')]])
        env['LIB'] = ';'.join(win(p) for p in [vc / 'lib/x64', *[
            sdk / 'Lib' / sdk_version / name / 'x64' for name in ('ucrt', 'um')]])
        converted = []
        for arg in map(str, args):
            if arg.startswith('/') and Path(arg).exists():
                arg = win(arg)
            for prefix in ('/I', '/Fo', '/Fe', '/Fp', '/FI', '/OUT:', '/DEF:', '/LIBPATH:', '/MAP:'):
                if arg.startswith(prefix + '/'):
                    arg = prefix + win(arg[len(prefix):])
                    break
            converted.append(arg)
        command = ['wine64', str(vc / 'bin/Hostx64/x64' / (tool + '.exe')), *converted]
    subprocess.run(command, cwd=ROOT, env=env, check=True, timeout=900)


def version():
    """VERSION holds MAJOR.MINOR.PATCH; IW_BUILD selects the build counter."""
    parts = (ROOT / 'VERSION').read_text().strip().split('.') + [os.environ.get('IW_BUILD', '1')]
    if len(parts) != 4 or not all(p.isdigit() for p in parts):
        raise ValueError('VERSION must be MAJOR.MINOR.PATCH')
    return parts


def flags():
    major, minor, patch, build = version()
    args = ['/nologo', '/EHsc', '/std:c++latest', '/MD', '/O2', '/utf-8', '/Zc:preprocessor',
            '/DNOMINMAX', '/DWIN32_LEAN_AND_MEAN', '/DSPDLOG_COMPILED_LIB',
            '/DSPDLOG_FMT_EXTERNAL', '/DENABLE_SKYRIM_SE=1', '/DENABLE_SKYRIM_AE=1',
            '/DENABLE_SKYRIM_VR=1', '/DHAS_SKYRIM_MULTI_TARGETING=1',
            '/DWINVER=0x0601', '/D_WIN32_WINNT=0x0601', '/DNDEBUG', '/wd4005',
            f'/DIW_VERSION_MAJOR={major}', f'/DIW_VERSION_MINOR={minor}',
            f'/DIW_VERSION_PATCH={patch}', f'/DIW_VERSION_BUILD={build}']
    return args + ['/I' + str(p) for p in [FMT / 'include', BUNDLE / 'include',
        BUNDLE / 'extern/openvr/headers', SUPPORT / 'include', SUPPORT / 'include/directxtk',
        ROOT / 'include', ORT / 'build/native/include']]


def compile_source(source):
    extra = ['/FIRE/Skyrim.h'] if 'plugin' in source.parts else []
    compiler('cl', flags() + extra + ['/c', '/Fo' + str(BUILD / (source.stem + '.obj')), str(source)])


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    sources = SOURCES + [FMT / 'src/format.cc', FMT / 'src/os.cc']
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get('JOBS', 4))) as pool:
        list(pool.map(compile_source, sources))
    compiler('link', ['/NOLOGO', '/DLL', '/OUT:' + str(BUILD / (NAME + '.dll')),
                      *[str(BUILD / (p.stem + '.obj')) for p in sources],
                      *['/LIBPATH:' + str(p) for p in (BUNDLE / 'lib', SUPPORT / 'lib')], *LIBRARIES])


def package():
    label = '.'.join(version())
    stage = ROOT / 'build/package'
    shutil.rmtree(stage, ignore_errors=True)
    plugins = stage / 'SKSE/Plugins'
    assets = plugins / NAME
    assets.mkdir(parents=True)
    shutil.copy2(BUILD / (NAME + '.dll'), plugins)
    shutil.copy2(ROOT / 'dist-files' / (NAME + '.ini'), plugins)
    for name in MODEL_FILES:
        shutil.copy2(ROOT / 'models' / name, assets)
    # The target poses are baked from NVIDIA's sample clips (tools/make_targets.py),
    # which are licensed for evaluation only: they go into a build for your own
    # use and are left out of one made with IW_PUBLIC=1.
    targets = ROOT / 'models' / 'targets.bin'
    if targets.exists() and not os.environ.get('IW_PUBLIC'):
        shutil.copy2(targets, assets)
    shutil.copytree(ROOT / 'models/licenses', assets / 'licenses')
    native = ORT / 'runtimes/win-x64/native'
    for dll in (native / 'onnxruntime.dll', native / 'onnxruntime_providers_shared.dll', DML):
        shutil.copy2(dll, assets)
    (stage / 'README.txt').write_text(
        (ROOT / 'dist-files/README.txt').read_text().replace('@VERSION@', label))
    # A .zip with SKSE/ at its top: Mod Organizer 2 and Vortex install it as it is.
    out = ROOT / 'dist' / f'{NAME}-{label}.zip'
    out.parent.mkdir(exist_ok=True)
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(stage.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(stage).as_posix())
    print(out)


if __name__ == '__main__':
    build()
    if sys.argv[1:] == ['package']:
        package()
