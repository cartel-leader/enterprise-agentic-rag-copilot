"""Conservative unit-family check for explicit quantity questions. No conversion or guesses."""

import re

FAMILIES = (
    r"milliseconds?|seconds?|minutes?|hours?|days?|weeks?|months?|years?",
    r"(?:kilo|mega|giga|tera)?bytes?|[kmgt]i?b",
    r"millimeters?|centimeters?|meters?|kilometers?|feet|inches|miles?",
    r"milligrams?|grams?|kilograms?|pounds?",
    r"percent(?:age)?",
    r"dollars?|rupees?|euros?|usd|inr|eur",
)
NUMBER = r"(?:\d+(?:[.,]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|sixty|hundred|thousand)"


def unit_gap(question, answer):
    for family in FAMILIES:
        unit = rf"(?:{family})\b"
        if re.search(rf"\b(?:how many|how much|in)\s+(?:business\s+)?{unit}", question, re.I):
            if not re.search(rf"\b{NUMBER}\s*(?:business\s+)?{unit}", answer, re.I):
                return True
    return False
