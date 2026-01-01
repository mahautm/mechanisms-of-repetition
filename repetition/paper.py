"""Every figure of the paper and every reported number, from data/tables. CPU, about a minute.

  python -m repetition.paper        -> figures/main/, figures/appendix/, results.md
"""
from repetition import report
from repetition.figures import development, entropy, heads


def main():
    for m in (development, heads, entropy, report):
        m.main()


if __name__ == "__main__":
    main()
