"""Convenience entry point so the user can run `python main.py <command>`.

Without this file you'd have to do `python -m src.cli`, which is equivalent
but a little less discoverable for someone opening the project folder fresh.

The actual CLI is defined in `src/cli.py` — this is purely a passthrough.
"""

from src.cli import main

# Standard Python idiom: only run when this file is executed directly,
# not when it's imported by another module.
if __name__ == "__main__":
    main()
