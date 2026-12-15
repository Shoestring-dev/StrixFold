"""Money helpers for the invoice report."""


def format_cents(cents):
    """Format a non-negative whole number of cents as a dollar string."""
    dollars = cents // 100
    remainder = cents % 100
    return f"${dollars}.{remainder}"
