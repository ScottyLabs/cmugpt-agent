"""Compare the addresses of CMU pages."""

import re


def address_key(url: str) -> str:
    """Return a form of an address that ignores differences with no effect.

    These are the scheme, `www.`, the fragment, `index.html`, and a final slash.
    """
    address = url.strip().split("#")[0]
    address = re.sub(r"^https?://(www\.)?", "", address, flags=re.IGNORECASE)
    return address.removesuffix("index.html").rstrip("/")
