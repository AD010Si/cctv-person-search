"""Structured queries over Market-1501 attributes, rendered as English in two independent phrasings.

A query is a tuple of constraints such as (("gender", "female"), ("up", "red"), ("backpack", True)). A person is
relevant when every constraint holds. Phrasing "A" is used only for test queries; phrasing "B" only for training
captions, so a model trained on B cannot score well by memorising A's sentence templates.
"""
import random

from .attributes import DOWN_COLORS, UP_COLORS

CARRY = ("backpack", "bag", "handbag")


def holds(person, key, val):
    if key in ("up", "down"):
        return val in person.value(key)
    return person.value(key) == val


def relevant(person, query):
    return all(holds(person, k, v) for k, v in query)


# --- English ---------------------------------------------------------------------------------------------------
_A = dict(
    subject={"male": "a man", "female": "a woman", None: "a person"},
    up="in a {} top", down="wearing {} bottoms", dress="wearing a dress or skirt", pants="wearing trousers",
    short_lower="in shorts or a short skirt", long_lower="in long trousers or a long skirt",
    short_sleeve="in short sleeves", long_sleeve="in long sleeves", hat="wearing a hat", long_hair="with long hair",
    short_hair="with short hair", backpack="carrying a backpack", bag="carrying a shoulder bag",
    handbag="carrying a handbag")
_B = dict(
    subject={"male": "male pedestrian", "female": "female pedestrian", None: "pedestrian"},
    up="{} shirt", down="{} lower-body clothes", dress="skirt", pants="pants",
    short_lower="short lower garment", long_lower="long lower garment", short_sleeve="short-sleeved",
    long_sleeve="long-sleeved", hat="with a cap", long_hair="long-haired", short_hair="short-haired",
    backpack="with a rucksack", bag="with a bag on the shoulder", handbag="holding a hand bag")


def render(query, phrasing="A"):
    P = _A if phrasing == "A" else _B
    d = dict(query)
    parts = []
    for k, v in query:
        if k == "gender":
            continue
        if k in ("up", "down"):
            parts.append(P[k].format(v))
        elif k == "lower_type":
            parts.append(P[v])
        elif k == "lower_length":
            parts.append(P[f"{v}_lower"])
        elif k == "sleeve":
            parts.append(P[f"{v}_sleeve"])
        elif k == "hair":
            parts.append(P[f"{v}_hair"])
        elif k == "hat" and v:
            parts.append(P["hat"])
        elif k in CARRY and v:
            parts.append(P[k])
    subj = P["subject"][d.get("gender")]
    if phrasing == "A":
        return "a photo of " + " ".join([subj] + parts) if parts else f"a photo of {subj}"
    return f"{subj}, " + ", ".join(parts) if parts else subj


# --- query sets ----------------------------------------------------------------------------------------------------
def atoms():
    """Every single constraint the labels support (absence constraints like 'no hat' are left out: hard to phrase)."""
    a = [("gender", g) for g in ("male", "female")]
    a += [("up", c) for c in UP_COLORS] + [("down", c) for c in DOWN_COLORS]
    a += [("lower_type", "dress"), ("lower_type", "pants"), ("lower_length", "short"), ("lower_length", "long"),
          ("sleeve", "long"), ("sleeve", "short"), ("hair", "long"), ("hat", True)]
    a += [(c, True) for c in CARRY]
    return a


def test_queries(people, min_relevant=3):
    """Single attributes, then combinations a CCTV operator would type: gender x top colour, top x bottom colour,
    gender x top x bottom, + something carried. Kept if >= min_relevant test identities match.
    Returns list of (family, query)."""
    A = atoms()
    gender = [a for a in A if a[0] == "gender"]
    up = [a for a in A if a[0] == "up"]
    down = [a for a in A if a[0] == "down"]
    carry = [a for a in A if a[0] in CARRY]
    fams = {
        "1 attribute": [(a,) for a in A],
        "gender + top": [(g, u) for g in gender for u in up],
        "top + bottom": [(u, d) for u in up for d in down],
        "gender + carrying": [(g, c) for g in gender for c in carry],
        "gender + top + bottom": [(g, u, d) for g in gender for u in up for d in down],
        "top + bottom + carrying": [(u, d, c) for u in up for d in down for c in carry],
    }
    out = []
    for fam, qs in fams.items():
        for q in qs:
            if sum(relevant(p, q) for p in people.values()) >= min_relevant:
                out.append((fam, q))
    return out


def person_constraints(p):
    """All true constraints of a person (the pool training captions are sampled from)."""
    c = [("gender", p.gender)] + [("up", x) for x in sorted(p.up)] + [("down", x) for x in sorted(p.down)]
    c += [("lower_type", p.lower_type), ("lower_length", p.lower_length), ("sleeve", p.sleeve), ("hair", p.hair)]
    c += [(k, True) for k in ("hat",) + CARRY if p.value(k)]
    return c


def train_captions(people, per_person=24, seed=0):
    """(pid, query, caption) in phrasing B: random subsets of each training person's true attributes."""
    rng = random.Random(seed)
    out = []
    for pid, p in sorted(people.items()):
        cons = person_constraints(p)
        for _ in range(per_person):
            k = rng.randint(1, min(5, len(cons)))
            sub = rng.sample(cons, k)
            sub.sort(key=lambda kv: [c[0] for c in cons].index(kv[0]))
            out.append((pid, tuple(sub), render(tuple(sub), "B")))
    return out


def all_queries_text(people):
    """Every distinct test query string in both phrasings (B only to measure sensitivity to wording)."""
    return sorted({render(q, ph) for _, q in test_queries(people) for ph in "AB"})
