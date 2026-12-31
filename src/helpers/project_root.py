from pathlib import Path

def find_project_root() -> Path:
    for directory in Path(__file__).resolve().parents:
        if (directory / "pyproject.toml").exists():
            return directory
    raise FileNotFoundError("Project root not found")

PROJECT_ROOT = find_project_root().resolve()
