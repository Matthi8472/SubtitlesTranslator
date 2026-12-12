"""PyInstaller entry: console CLI."""

import sys

from subtrans.__main__ import main

if __name__ == "__main__":
    sys.exit(main(["--cli", *sys.argv[1:]]))
