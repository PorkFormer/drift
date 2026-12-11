"""Natural tied E/H and separate-role diagnostic interventions (E, W, B)."""

from itertools import product


def conditions():
    for start in (150, 200):
        for eh, backbone in product(range(2), repeat=2):
            yield start, "tied", eh, eh, backbone
    for e, w, b in product(range(2), repeat=3):
        yield 150, "split", e, w, b


def name(start, mode, e, w, b):
    return f"S{start}_S300_{mode}_E{e}W{w}B{b}"


if __name__ == "__main__":
    for condition in conditions():
        print(*condition)
