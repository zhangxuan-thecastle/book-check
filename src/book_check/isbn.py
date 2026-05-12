import re

_ISBN13_RE = re.compile(r'97[89][- \d]{10,17}\d')
# ISBN-10: 9 digits + (digit | X), allowing dashes/spaces
_ISBN10_RE = re.compile(r'(?<!\d)(?:\d[- ]?){9}[\dXx](?!\d)')


def validate_isbn13(isbn: str) -> bool:
    digits = re.sub(r'[- ]', '', isbn)
    if len(digits) != 13 or not digits.isdigit():
        return False
    total = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(digits[:12]))
    return (10 - total % 10) % 10 == int(digits[12])


def validate_isbn10(isbn: str) -> bool:
    digits = re.sub(r'[- ]', '', isbn).upper()
    if len(digits) != 10:
        return False
    if not (digits[:9].isdigit() and (digits[9].isdigit() or digits[9] == 'X')):
        return False
    total = sum((10 - i) * int(d) for i, d in enumerate(digits[:9]))
    last = 10 if digits[9] == 'X' else int(digits[9])
    return (total + last) % 11 == 0


def isbn10_to_isbn13(isbn10: str) -> str:
    """Convert a valid ISBN-10 to its ISBN-13 (978 prefix) form."""
    digits = re.sub(r'[- ]', '', isbn10).upper()
    core12 = '978' + digits[:9]
    total = sum(int(d) * (1 if i % 2 == 0 else 3) for i, d in enumerate(core12))
    check = (10 - total % 10) % 10
    return core12 + str(check)


def normalize_isbn13(raw: str) -> str | None:
    """Clean and validate a candidate ISBN-13 string. Returns 13-digit string or None."""
    digits = re.sub(r'[- ]', '', raw)
    if len(digits) == 13 and digits[:3] in ('978', '979') and validate_isbn13(digits):
        return digits
    return None


def find_isbn_in_text(text: str) -> str | None:
    """Return first valid ISBN-13 found in text.  Tries ISBN-13 first, then
    falls back to ISBN-10 (which is converted to its 978-prefix ISBN-13)."""
    for match in _ISBN13_RE.finditer(text):
        isbn = normalize_isbn13(match.group())
        if isbn:
            return isbn

    for match in _ISBN10_RE.finditer(text):
        candidate = match.group()
        if validate_isbn10(candidate):
            return isbn10_to_isbn13(candidate)

    return None

