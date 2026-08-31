"""File system utilities module

Provides convenience functions for file and directory operations:
- ensure_dir: Create directory if it doesn't exist
- read_text: Read text file
- write_text: Write text file
"""
import os


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
