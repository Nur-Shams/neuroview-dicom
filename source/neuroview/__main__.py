"""Allow launching via `python -m neuroview`."""

from neuroview.app import main

if __name__ == "__main__":
    raise SystemExit(main())
