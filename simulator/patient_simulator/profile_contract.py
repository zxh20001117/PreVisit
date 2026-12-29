"""Detect repetition in optional style examples."""

import re


def mechanical_repetition(text: str, *, minimum_characters=48, minimum_repeats=12):
    """Return quantitative repetition diagnostics, never the repeated text."""
    longest = None
    for period in range(1, 17):
        pattern = r"(.{" + str(period) + r"})\1{" + str(minimum_repeats - 1) + r",}"
        for match in re.finditer(pattern, text, flags=re.DOTALL):
            characters = len(match.group())
            if characters >= minimum_characters and (longest is None or characters > longest["characters"]):
                longest = {"period_characters": period, "repeat_count": characters // period,
                           "characters": characters, "offset": match.start()}
    return longest
