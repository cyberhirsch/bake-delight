# PyInstaller: a folder app, BakeDelight/ with BakeDelight.exe (the interface), BakeDelightDebug.exe (the
# same with a console showing the log), BakeDelightJob.exe (the scan job the interface starts) and
# bake-delight.exe (the command line and the MCP server).
# It runs from any folder without installing and without admin rights.
#     pyinstaller packaging/BakeDelight.spec --noconfirm      (models/*.onnx must be present)
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent
paths = [str(ROOT / "scanopt"), str(ROOT / "training"), str(ROOT)]
models = sorted((ROOT / "models").glob("*.onnx"))
if not models:
    raise SystemExit("no de-lighter model in models/")

datas = [(str(model), "models") for model in models]
binaries, hidden = [], []
for package in ("customtkinter", "tkinterdnd2", "OpenGL", "pyopengltk", "embreex", "xatlas", "fast_simplification", "trimesh"):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hidden += package_hidden
excludes = ["torch", "torchvision", "matplotlib", "IPython", "pytest"]
# mcp.cli is mcp's own command line: it needs typer and exits on import without it.
mcp_datas, mcp_binaries = collect_data_files("mcp"), []
mcp_hidden = collect_submodules("mcp", filter=lambda name: not name.startswith("mcp.cli"))

app = Analysis([str(ROOT / "packaging" / "app.py")], pathex=paths, datas=datas, binaries=binaries,
               hiddenimports=hidden, excludes=[*excludes, "mcp"])
cli = Analysis([str(ROOT / "packaging" / "cli.py")], pathex=paths, datas=[*datas, *mcp_datas],
               binaries=[*binaries, *mcp_binaries], hiddenimports=[*hidden, *mcp_hidden], excludes=excludes)
job = Analysis([str(ROOT / "packaging" / "job.py")], pathex=paths, hiddenimports=["autoremesher", "quadwild"],
               excludes=[*excludes, "mcp"])

app_pyz = PYZ(app.pure)
app_exe = EXE(app_pyz, app.scripts, [], exclude_binaries=True, name="BakeDelight", console=False,
              uac_admin=False)
debug_exe = EXE(app_pyz, app.scripts, [], exclude_binaries=True, name="BakeDelightDebug", console=True,
                uac_admin=False)
job_exe = EXE(PYZ(job.pure), job.scripts, [], exclude_binaries=True, name="BakeDelightJob", console=True,
              uac_admin=False)
cli_exe = EXE(PYZ(cli.pure), cli.scripts, [], exclude_binaries=True, name="bake-delight", console=True,
              uac_admin=False)
COLLECT(app_exe, debug_exe, app.binaries, app.datas, job_exe, job.binaries, job.datas,
        cli_exe, cli.binaries, cli.datas, name="BakeDelight")
