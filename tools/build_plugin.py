#!/usr/bin/env python3
"""Build BettererWalkAndRun.dll with MSVC (under Wine on Linux) and package it.

  tools/build_plugin.py            compile and link build/win/BettererWalkAndRun.dll
  tools/build_plugin.py package    also write dist/BettererWalkAndRun-<version>.zip
  tools/build_plugin.py check      also link build/win/device_check.exe (tests/device_check.cc)

IW_DEPS points at a directory holding `commonlib/{prebuilt,support,fmt,msvc}`
and `dml/` (the onnxruntime DirectML, DirectML and Direct3D 12 Agility NuGet
packages). The package
needs NVIDIA's ARDY graphs in models/ (ardy_history.onnx, ardy_step.onnx,
ardy_decode.onnx, ardy_contract.bin) and the baked sentences in models/prompts.
The small text encoder (models/text_small, made by tools/distill) goes in the
package and is what lets sentences be changed in game. The encoder it was
distilled from (models/text_encoder, made by tools/export_text_encoder.py) is
several gigabytes and is not packaged at all.
"""
import concurrent.futures
import hashlib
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
# Microsoft.Direct3D.D3D12 1.619.5 (SDK version 619, iw/device_factory.h): the
# Direct3D 12 a device of the model's own is made by where Windows' has no
# device factory. Shipped unchanged, in Agility/.
AGILITY = DEPS / 'dml/microsoft.direct3d.d3d12/build/native/bin/x64/D3D12Core.dll'
AGILITY_SHA256 = 'eddf4cff4eda8162624b88694ad2adf4b09bc5aee6339191f39adf8ae48b41e7'
BUILD = ROOT / 'build/win'
NAME = 'BettererWalkAndRun'
# The MotionBricks generator this mod used before ARDY is no longer built.
RETIRED = {'soma.cc', 'model.cc', 'targets.cc'}
SOURCES = sorted(p for p in (ROOT / 'src').rglob('*.cc') if p.name not in RETIRED)
LIBRARIES = ['CommonLibSSE.lib', 'openvr_api.lib', 'spdlog.lib', 'DirectXTK.lib',
             'advapi32.lib', 'bcrypt.lib', 'D3D11.lib', 'd3dcompiler.lib', 'dbghelp.lib',
             'DXGI.lib', 'delayimp.lib', 'ole32.lib', 'version.lib', 'user32.lib', 'shell32.lib', 'uuid.lib']
MODEL_FILES = ['ardy_history.onnx', 'ardy_step.onnx', 'ardy_decode.onnx', 'ardy_contract.bin']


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
    # The sentences baked beforehand, and the small text encoder for new ones.
    shutil.copytree(ROOT / 'models/prompts', assets / 'prompts')
    small = ROOT / 'models/text_small'
    if all((small / name).exists() for name in SMALL_ENCODER_FILES):
        (assets / 'text_small').mkdir()
        for name in SMALL_ENCODER_FILES:
            shutil.copy2(small / name, assets / 'text_small')
    else:
        print('note: models/text_small is not built (tools/distill): sentences can then be changed in game '
              'only by baking them off line (tools/bake_prompts.py)')
    shutil.copytree(ROOT / 'models/licenses', assets / 'licenses')
    native = ORT / 'runtimes/win-x64/native'
    for dll in (native / 'onnxruntime.dll', native / 'onnxruntime_providers_shared.dll', DML):
        shutil.copy2(dll, assets)
    if hashlib.sha256(AGILITY.read_bytes()).hexdigest() != AGILITY_SHA256:
        raise ValueError(f'{AGILITY} is not the D3D12Core.dll of Microsoft.Direct3D.D3D12 1.619.5')
    (assets / 'Agility').mkdir()
    shutil.copy2(AGILITY, assets / 'Agility')
    (stage / 'README.txt').write_text(
        (ROOT / 'dist-files/README.txt').read_text().replace('@VERSION@', label))
    # A .zip with SKSE/ at its top: Mod Organizer 2 and Vortex install it as it is.
    out = ROOT / 'dist' / f'{NAME}-{label}.zip'
    write_archive(out, stage)
    print(out)


def write_archive(out, stage):
    out.parent.mkdir(exist_ok=True)
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path in sorted(stage.rglob('*')):
            if path.is_file():
                stored = path.suffix in ('.data', '.onnx')
                archive.write(path, path.relative_to(stage).as_posix(), zipfile.ZIP_STORED if stored else None)


SMALL_ENCODER_FILES = ('text_small.onnx', 'tokenizer.bin')


def check():
    """The runtime alone as a program, to try the graphics device on a real card."""
    source = ROOT / 'tests/device_check.cc'
    compile_source(source)
    compiler('link', ['/NOLOGO', '/OUT:' + str(BUILD / 'device_check.exe'), str(BUILD / 'device_check.obj'),
                      str(BUILD / 'runtime.obj'), 'DXGI.lib'])


if __name__ == '__main__':
    build()
    if sys.argv[1:] == ['check']:
        check()
    if sys.argv[1:] == ['package']:
        package()
