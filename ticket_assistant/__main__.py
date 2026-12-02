"""Allow running via `python3 -m ticket_assistant`."""
import sys

from .main import main

if __name__ == "__main__":
    sys.exit(main())
