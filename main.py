"""Fast Futoshiki solver for batches of grids up to 8 by 8.

Domains are bitmasks. Propagation carries inequality
bounds through empty cells and removes fixed values
from rows and columns, then search branches on the
cell with the fewest remaining values.
Every puzzle has exactly one solution, so the first
complete assignment propagation reaches is the answer.
"""

import os
import sys

sys.setrecursionlimit(10000)


def propagate(dom, n, less):
    """Prune domains in place; return False on contradiction."""
    changed = True
    while changed:
        changed = False
        # Fixed values leave their row and column.
        for r in range(n):
            fixed = 0
            for c in range(n):
                d = dom[r * n + c]
                if d and not d & (d - 1):
                    if fixed & d:
                        return False
                    fixed |= d
            for c in range(n):
                i = r * n + c
                if dom[i] & (dom[i] - 1):
                    new = dom[i] & ~fixed
                    if not new:
                        return False
                    if new != dom[i]:
                        dom[i] = new
                        changed = True
        for c in range(n):
            fixed = 0
            for r in range(n):
                d = dom[r * n + c]
                if d and not d & (d - 1):
                    if fixed & d:
                        return False
                    fixed |= d
            for r in range(n):
                i = r * n + c
                if dom[i] & (dom[i] - 1):
                    new = dom[i] & ~fixed
                    if not new:
                        return False
                    if new != dom[i]:
                        dom[i] = new
                        changed = True
        # a < b bounds both domains, filled or not.
        for a, b in less:
            da, db = dom[a], dom[b]
            max_b = db.bit_length() - 1
            min_a = (da & -da).bit_length() - 1
            new_a = da & ((1 << max_b) - 1)
            new_b = db & ~((1 << (min_a + 1)) - 1)
            if not new_a or not new_b:
                return False
            if new_a != da:
                dom[a] = new_a
                changed = True
            if new_b != db:
                dom[b] = new_b
                changed = True
    return True


def solve(dom, n, less):
    """Return solved domains, or None if inconsistent."""
    if not propagate(dom, n, less):
        return None
    # Branch on the smallest domain larger than one.
    best = -1
    best_size = n + 1
    for i, d in enumerate(dom):
        size = d.bit_count()
        if 1 < size < best_size:
            best, best_size = i, size
            if size == 2:
                break
    if best < 0:
        return dom
    d = dom[best]
    while d:
        bit = d & -d
        d ^= bit
        trial = dom[:]
        trial[best] = bit
        result = solve(trial, n, less)
        if result is not None:
            return result
    return None


def main():
    """Read the batch file and write every solved grid."""
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        nums = list(map(int, handle.read().split()))
    pos = 1
    out = []
    for _ in range(nums[0]):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        full = (1 << n) - 1
        dom = []
        for _ in range(n * n):
            v = nums[pos]
            pos += 1
            dom.append(1 << (v - 1) if v else full)
        less = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            less.append((r1 * n + c1, r2 * n + c2))
        solved = solve(dom, n, less)
        for r in range(n):
            out.append(" ".join(
                str(solved[r * n + c].bit_length()) for c in range(n)
            ))
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w") as handle:
        handle.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
