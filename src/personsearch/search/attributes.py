"""Market-1501 attribute labels (Lin et al., "Improving person re-identification by attribute and identity learning").

27 labels per identity (not per image), 751 train + 750 test identities, coded 1/2 in market_attribute.mat.
Decoded here into readable values; codes checked against crops (0001: woman, short white dress; 0004: red top;
0215: hat).
"""
from dataclasses import dataclass, field

import numpy as np

UP_COLORS = ("black", "white", "red", "purple", "yellow", "gray", "blue", "green")
DOWN_COLORS = ("black", "white", "pink", "purple", "yellow", "gray", "blue", "green", "brown")
AGES = {1: "young", 2: "teenager", 3: "adult", 4: "old"}


@dataclass(frozen=True)
class Person:
    pid: int
    gender: str                    # male | female
    hair: str                      # short | long
    sleeve: str                    # long | short
    lower_length: str              # long | short
    lower_type: str                # dress | pants
    hat: bool
    backpack: bool
    bag: bool                      # shoulder bag
    handbag: bool
    age: str
    up: frozenset = field(default_factory=frozenset)       # upper-body colours
    down: frozenset = field(default_factory=frozenset)     # lower-body colours

    def value(self, key):
        return getattr(self, key)


def load(path):
    """-> {'train': {pid: Person}, 'test': {pid: Person}}"""
    import scipy.io as sio
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["market_attribute"]
    out = {}
    for split in ("train", "test"):
        s = getattr(m, split)
        g = {k: np.asarray(getattr(s, k)) for k in s._fieldnames}
        people = {}
        for i, pid in enumerate(g["image_index"]):
            yes = lambda k: bool(g[k][i] == 2)  # noqa: E731
            people[int(pid)] = Person(
                pid=int(pid), gender="female" if yes("gender") else "male", hair="long" if yes("hair") else "short",
                sleeve="short" if yes("up") else "long", lower_length="short" if yes("down") else "long",
                lower_type="pants" if yes("clothes") else "dress", hat=yes("hat"), backpack=yes("backpack"),
                bag=yes("bag"), handbag=yes("handbag"), age=AGES[int(g["age"][i])],
                up=frozenset(c for c in UP_COLORS if yes("up" + c)),
                down=frozenset(c for c in DOWN_COLORS if yes("down" + c)))
        out[split] = people
    return out
