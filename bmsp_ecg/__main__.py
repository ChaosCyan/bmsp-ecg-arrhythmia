"""Allow ``python -m bmsp_ecg`` to invoke the command-line interface."""

from .pipeline import main

if __name__ == "__main__":
    main()
