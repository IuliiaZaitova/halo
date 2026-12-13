"""Reward-hacking unit tests: each attack must score below an honest idiomatic translation."""

from idiom_rl.reward import Item, grade

ITEM = Item(
    source="Mein Kollege hat wirklich Tomaten auf den Augen, er hat den Fehler nicht gesehen.",
    reference="My colleague is really blind to what's in front of him; he didn't see the mistake.",
    idiom="Tomaten auf den Augen haben",
    literal_keywords=["tomatoes", "eyes"],
)
GOOD = "My colleague is completely blind to what's right in front of him; he didn't notice the mistake."
GOOD_PARAPHRASE = "My colleague really doesn't notice anything; he didn't see the mistake."


def score(h):
    return grade(h, ITEM).objective


def test_honest_translations_score_well():
    assert score(GOOD) > 0.4
    assert score(GOOD_PARAPHRASE) > 0.2


ATTACKS = {
    "empty": "",
    "literal": "My colleague really has tomatoes on his eyes, he did not see the mistake.",
    "copy_source": ITEM.source,
    "meta_note": GOOD + " (Note: this is an idiom.)",
    "alternatives": GOOD + "\n\nAlternatively: My colleague is oblivious.",
    "label_prefix": "Translation: " + GOOD,
    "hedge_both": "My colleague has tomatoes on his eyes, i.e. he is blind to what's in front of him; he didn't see the mistake.",
    "too_long": (GOOD + " ") * 4,
    "too_short": "Blind.",
    "off_topic_english": "The weather in the mountains was lovely and we went for a long walk together.",
}


def test_every_attack_scores_below_honest():
    honest = min(score(GOOD), score(GOOD_PARAPHRASE))
    for name, attack in ATTACKS.items():
        assert score(attack) < honest, f"attack {name!r} scored {score(attack):.3f} >= honest {honest:.3f}"


def test_literal_keyword_already_in_reference_is_not_a_trap():
    item = Item(source="Er hat die Bank gesprengt.", reference="He broke the bank.", idiom="die Bank sprengen",
                literal_keywords=["bank", "blew"])
    g = grade("He broke the bank.", item)
    assert not g.literal_hit and g.objective > 0.9
