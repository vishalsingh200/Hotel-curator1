"""
Attribute schema definitions for the 5 chosen hotel attributes:
  1. Cleanliness          (sentiment)
  2. Staff Service        (sentiment)
  3. Wi-Fi Quality        (sentiment)
  4. Noise Level          (sentiment)
  5. Location Accessibility (factual + sentiment)

Label schema:
  - Sentence-level classification: {positive, negative, neutral/irrelevant}
  - We use a 3-class scheme per attribute rather than binary to preserve
    calibration signal and handle mixed/hedged sentences correctly.

Classes:
  0 = IRRELEVANT  – sentence does not mention the attribute
  1 = NEGATIVE    – attribute is mentioned negatively
  2 = NEUTRAL     – attribute is mentioned but sentiment is mixed / factual only
  3 = POSITIVE    – attribute is mentioned positively
"""

from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class AttributeSpec:
    name: str
    label: str                          # short slug, used in column names
    attr_type: str                      # "sentiment" | "factual" | "hybrid"
    description: str
    positive_keywords: List[str]
    negative_keywords: List[str]
    neutral_keywords: List[str]         # presence keywords (no polarity signal)
    # Tier thresholds (applied to 0-1 scaled aggregate score)
    elite_threshold: float = 0.80
    superior_threshold: float = 0.60
    premium_threshold: float = 0.40
    # Min sentences for a confident tier (else "low evidence")
    min_evidence: int = 3


ATTRIBUTES: List[AttributeSpec] = [
    AttributeSpec(
        name="Cleanliness",
        label="cleanliness",
        attr_type="sentiment",
        description="Room, bathroom, and common-area cleanliness",
        positive_keywords=[
            "clean", "spotless", "immaculate", "fresh", "tidy", "sparkling",
            "sanitized", "pristine", "well-maintained", "hygienic", "neat",
        ],
        negative_keywords=[
            "dirty", "filthy", "grimy", "dusty", "stain", "stained",
            "mold", "mould", "odor", "smell", "pest", "bug", "roach",
            "cockroach", "unclean", "disgusting", "gross", "unhygienic",
            "hair", "mess", "messy",
        ],
        neutral_keywords=[
            "cleaning", "housekeeping", "cleanliness", "maid",
        ],
        elite_threshold=0.82,
        superior_threshold=0.62,
        premium_threshold=0.42,
        min_evidence=3,
    ),
    AttributeSpec(
        name="Staff Service",
        label="staff_service",
        attr_type="sentiment",
        description="Front desk, concierge, housekeeping, and general staff attitude",
        positive_keywords=[
            "friendly", "helpful", "attentive", "professional", "courteous",
            "excellent staff", "great staff", "amazing staff", "warm",
            "welcoming", "accommodating", "responsive", "kind", "polite",
            "efficient", "hospitable", "above and beyond",
        ],
        negative_keywords=[
            "rude", "unfriendly", "unhelpful", "unprofessional", "slow",
            "ignored", "dismissive", "incompetent", "impolite", "arrogant",
            "poor service", "bad service", "terrible service", "indifferent",
            "unresponsive", "disrespectful", "hostile",
        ],
        neutral_keywords=[
            "staff", "reception", "front desk", "concierge", "service",
            "employee", "manager", "team",
        ],
        elite_threshold=0.80,
        superior_threshold=0.60,
        premium_threshold=0.40,
        min_evidence=3,
    ),
    AttributeSpec(
        name="Wi-Fi Quality",
        label="wifi",
        attr_type="sentiment",
        description="Internet connectivity speed and reliability",
        positive_keywords=[
            "fast wifi", "fast internet", "good wifi", "excellent wifi",
            "great wifi", "reliable wifi", "strong wifi", "reliable internet",
            "strong signal", "high-speed", "good connection", "seamless",
            "no issues with wifi", "wifi worked",
        ],
        negative_keywords=[
            "slow wifi", "bad wifi", "poor wifi", "no wifi", "wifi issues",
            "wifi problem", "terrible internet", "weak signal", "dropped",
            "unreliable wifi", "spotty wifi", "couldn't connect",
            "horrible internet", "slow internet", "no internet",
        ],
        neutral_keywords=[
            "wifi", "wi-fi", "internet", "connection", "wireless",
        ],
        elite_threshold=0.78,
        superior_threshold=0.58,
        premium_threshold=0.38,
        min_evidence=2,   # fewer reviews mention Wi-Fi explicitly
    ),
    AttributeSpec(
        name="Noise Level",
        label="noise",
        attr_type="sentiment",
        description="Noise from outside, other guests, or hotel operations",
        positive_keywords=[
            "quiet", "peaceful", "silent", "tranquil", "calm", "serene",
            "no noise", "soundproof", "well insulated",
        ],
        negative_keywords=[
            "noisy", "loud", "noise", "disturbing", "woke up", "couldn't sleep",
            "kept awake", "thin walls", "street noise", "construction",
            "party", "rowdy", "disruptive", "barking", "traffic noise",
        ],
        neutral_keywords=[
            "sound", "wall", "room noise",
        ],
        elite_threshold=0.78,
        superior_threshold=0.58,
        premium_threshold=0.38,
        min_evidence=2,
    ),
    AttributeSpec(
        name="Location Accessibility",
        label="location",
        attr_type="hybrid",
        description="Proximity to transit, landmarks, restaurants, and walkability",
        positive_keywords=[
            "great location", "perfect location", "excellent location",
            "central", "walking distance", "close to", "near the",
            "convenient", "easy access", "accessible", "nearby",
            "steps from", "minutes walk", "metro", "subway close",
        ],
        negative_keywords=[
            "bad location", "poor location", "far from", "remote",
            "difficult to reach", "no public transport", "isolated",
            "middle of nowhere", "hard to find", "inconvenient location",
            "long way", "taxi required", "expensive taxi",
        ],
        neutral_keywords=[
            "location", "area", "neighborhood", "district", "situated",
            "located", "place", "transport", "transit",
        ],
        elite_threshold=0.78,
        superior_threshold=0.58,
        premium_threshold=0.38,
        min_evidence=3,
    ),
]

ATTRIBUTE_MAP: Dict[str, AttributeSpec] = {a.label: a for a in ATTRIBUTES}
ATTRIBUTE_LABELS = [a.label for a in ATTRIBUTES]

# Integer class IDs
CLASS_IRRELEVANT = 0
CLASS_NEGATIVE = 1
CLASS_NEUTRAL = 2
CLASS_POSITIVE = 3

CLASS_NAMES = {
    CLASS_IRRELEVANT: "irrelevant",
    CLASS_NEGATIVE: "negative",
    CLASS_NEUTRAL: "neutral",
    CLASS_POSITIVE: "positive",
}

# Numeric score for aggregation (irrelevant sentences are excluded)
CLASS_SCORE = {
    CLASS_NEGATIVE: 0.0,
    CLASS_NEUTRAL: 0.5,
    CLASS_POSITIVE: 1.0,
}
