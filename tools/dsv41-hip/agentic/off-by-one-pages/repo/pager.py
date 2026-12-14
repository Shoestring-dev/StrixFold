"""Tiny pagination helper: pages are 1-indexed."""


def page_count(total, per_page):
    """How many pages ``total`` items take at ``per_page`` per page."""
    return (total + per_page - 1) // per_page


def page_items(items, page, per_page):
    """Return the items on page ``page`` (page 1 is the first page)."""
    start = page * per_page
    end = start + per_page
    return items[start:end]
