# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

block_cipher = None

ROOT = Path(SPECPATH).resolve()

datas = [
    (str(ROOT / "src" / "semi_beam" / "data" / "materials_kgcm2.txt"), "semi_beam/data"),
    (str(ROOT / "assets" / "templates" / "memoria_base.docx"), "assets/templates"),
    (str(ROOT / "assets" / "branding" / "calculeitor.ico"), "assets/branding"),
]

a = Analysis(
    [str(ROOT / "scripts" / "run_app.py")],
    pathex=[
        str(ROOT / "src"),
        str(ROOT),
    ],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    # SVG export loads its backend dynamically; automatic discovery only sees QtAgg.
    hooksconfig={"matplotlib": {"backends": ["QtAgg", "SVG"]}},
    runtime_hooks=[],
    # Explicitly isolate alternative windows/drawing scripts from this app.
    # Public PDF and check_sections APIs remain available to external callers.
    excludes=["semi_beam.ui.main_window copy", "semi_beam.ui.section_check_panel-2",
              "semi_beam.ui.case_state", "legacy.fbd_desktop", "scripts.legacy_fbd_desktop"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="Calculeitor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "assets" / "branding" / "calculeitor.ico"),
)
