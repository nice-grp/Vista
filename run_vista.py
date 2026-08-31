#!/usr/bin/env python3
"""VISTA command-line entry point."""
import sys
import os

# Ensure the project root is on sys.path so `vista` is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vista.cli.main import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))