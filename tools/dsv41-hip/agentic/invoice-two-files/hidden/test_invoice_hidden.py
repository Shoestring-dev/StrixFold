"""Hidden grader for the invoice task. Usage: python3 test_invoice_hidden.py WORKSPACE."""

import os
import sys


def main():
    root = os.path.abspath(sys.argv[1])
    sys.path.insert(0, root)
    import money
    import report

    items = [("bolt", 2, 125), ("nut", 1, 5), ("washer", 4, 250)]
    failures = []

    def check(name, got, want):
        if got != want:
            failures.append(f"{name}: got {got!r}, want {want!r}")

    check("every item has a line", report.invoice_lines(items),
          ["bolt x 2: $2.50", "nut x 1: $0.05", "washer x 4: $10.00"])
    check("no items", report.invoice_lines([]), [])
    check("total", report.invoice_total(items), 1255)
    check("zero cents", money.format_cents(0), "$0.00")
    check("nine cents", money.format_cents(9), "$0.09")
    check("ninety-nine cents", money.format_cents(99), "$0.99")
    check("one dollar", money.format_cents(100), "$1.00")
    check("odd cents", money.format_cents(1205), "$12.05")
    check("large amount", money.format_cents(123456), "$1234.56")
    check("single item line", report.invoice_lines([("clip", 3, 7)]), ["clip x 3: $0.21"])

    if failures:
        print("invoice hidden test: FAIL")
        for line in failures:
            print(f"  {line}")
        return 1
    print("invoice hidden test: ok (10 checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
