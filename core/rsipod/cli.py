"""`rsipod` / `python3 -m rsipod`: local CLI for live-engine discovery, conformance, and doctor.

    rsipod list [--repo-root PATH] [--json]
    rsipod conformance <target> [--toy | --real] [--only ...] [--receipts ...] [--json]
    rsipod doctor [--repo-root PATH] [--engine NAME] [--strict] [--json]
"""
import sys

from . import lab_cli


def main(argv=None):
    return lab_cli.main(argv)


if __name__ == "__main__":
    sys.exit(main())
