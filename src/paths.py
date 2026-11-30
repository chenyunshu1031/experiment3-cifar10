"""Project paths and read compatibility for frozen pre-migration records."""

from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVE = DATA / "cifar-10-python.tar.gz"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
IMAGENET_WEIGHTS = CHECKPOINTS / "imagenet"
FOLLOWUP = RESULTS / "E50_E52_final_model_followup"
RUNS = ROOT / "reproduction_runs"


def best_checkpoint(run_folder):
    """Look up a published checkpoint or the best file of an independent run."""
    direct = run_folder / "best.pt"
    if run_folder.parent == RESULTS and not direct.is_file():
        return CHECKPOINTS / run_folder.name / direct.name
    return direct


def resolve_archived_path(value):
    """Resolve a repository-relative path recorded by an older freeze."""
    path = PurePosixPath(str(value).replace("\\", "/"))
    parts = path.parts
    if parts[:2] == ("04 正式实验", "results"):
        target = CHECKPOINTS if path.name == "best.pt" else RESULTS
        return target.joinpath(*parts[2:])
    if parts[:2] == ("02 环境与数据", "data"):
        return DATA.joinpath(*parts[2:])
    if parts[:2] == ("03 初期对比", "weights"):
        return IMAGENET_WEIGHTS.joinpath(*parts[2:])
    return ROOT.joinpath(*parts)
