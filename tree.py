
from pathlib import Path

IGNORE = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
}

def print_tree(root: Path, prefix: str = ""):
    entries = sorted(
        [
            p for p in root.iterdir()
            if p.name not in IGNORE
            and not (p.is_file() and p.suffix.lower() == ".dcm")
        ],
        key=lambda p: (not p.is_dir(), p.name.lower())
    )

    for idx, entry in enumerate(entries):
        connector = "└── " if idx == len(entries) - 1 else "├── "
        print(f"{prefix}{connector}{entry.name}")

        if entry.is_dir():
            extension = "    " if idx == len(entries) - 1 else "│   "
            print_tree(entry, prefix + extension)

if __name__ == "__main__":
    project_dir = Path(".")
    print(f"{project_dir.resolve().name}/")
    print_tree(project_dir)
