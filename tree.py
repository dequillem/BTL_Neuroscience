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

def print_tree(root: Path, prefix: str = "", max_depth: int = 2, current_depth: int = 1):
    # Dừng đệ quy nếu đã vượt quá độ sâu cho phép
    if current_depth > max_depth:
        return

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

        # Chỉ đi sâu vào thư mục con nếu chưa đạt tới max_depth
        if entry.is_dir() and current_depth < max_depth:
            extension = "    " if idx == len(entries) - 1 else "│   "
            print_tree(entry, prefix + extension, max_depth, current_depth + 1)

if __name__ == "__main__":
    project_dir = Path(".")
    print(f"{project_dir.resolve().name}/")
    # Truyền max_depth=3 để lấy cấp đầu tiên, thứ hai và thứ ba
    print_tree(project_dir, max_depth=3)
