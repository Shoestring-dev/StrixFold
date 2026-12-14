"""Hidden grader for the pager task. Usage: python3 test_pager_hidden.py WORKSPACE."""

import os
import sys


def main():
    root = os.path.abspath(sys.argv[1])
    sys.path.insert(0, root)
    import pager

    items = [f"item-{n}" for n in range(10)]
    failures = []

    def check(name, got, want):
        if got != want:
            failures.append(f"{name}: got {got!r}, want {want!r}")

    check("page 1 of 3", pager.page_items(items, 1, 3), items[0:3])
    check("page 2 of 3", pager.page_items(items, 2, 3), items[3:6])
    check("page 3 of 3", pager.page_items(items, 3, 3), items[6:9])
    check("short last page", pager.page_items(items, 4, 3), items[9:10])
    check("page past the end", pager.page_items(items, 9, 3), [])
    check("one page holds everything", pager.page_items(items, 1, 20), items)
    check("empty input", pager.page_items([], 1, 3), [])
    check("page_count", pager.page_count(10, 3), 4)
    check("page_count exact", pager.page_count(9, 3), 3)

    if failures:
        print("pager hidden test: FAIL")
        for line in failures:
            print(f"  {line}")
        return 1
    print("pager hidden test: ok (9 checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
