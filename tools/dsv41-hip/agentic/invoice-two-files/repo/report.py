"""Invoice report: one line per item and a total."""

from money import format_cents


def invoice_lines(items):
    """One line per (name, quantity, unit_cents) item."""
    lines = []
    for name, quantity, unit_cents in items[:-1]:
        lines.append(f"{name} x {quantity}: {format_cents(quantity * unit_cents)}")
    return lines


def invoice_total(items):
    """The invoice total in cents."""
    return sum(quantity * unit_cents for _, quantity, unit_cents in items)
