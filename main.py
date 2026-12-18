"""Fast Futoshiki solver: queue propagation plus hidden singles.

Domains are bitmasks of values 1..N. A work queue revisits only
peers and inequality neighbours of cells whose domain shrank:
singletons evict their value from row/column peers, and for
a < b the small side trims below max(b) while the large side
trims above min(a), carrying bounds through empty cells.
At each fixpoint, hidden singles (a value with one home left
in a row or column) are assigned and propagation resumes.
Longest inequality chains seed the domains, search branches
MRV seeding the queue with just the branched cell, and every
puzzle has exactly one solution.
"""

import os

STR = ("", "1", "2", "3", "4", "5", "6", "7", "8")
PEERS = {}
UNITS = {}


def layout(n):
    """Cached peers and row/column units for grid size n."""
    if n not in PEERS:
        PEERS[n] = [
            [r * n + cc for cc in range(n) if cc != c]
            + [rr * n + c for rr in range(n) if rr != r]
            for r in range(n) for c in range(n)
        ]
        UNITS[n] = (
            [[r * n + c for c in range(n)] for r in range(n)]
            + [[r * n + c for r in range(n)] for c in range(n)]
        )
    return PEERS[n], UNITS[n]


def solve(dom, peers, units, lt, gt, n, seed):
    """Propagate from seed cells, branch MRV; return dom or None."""
    queue = list(seed)
    inqueue = bytearray(n * n)
    for i in queue:
        inqueue[i] = 1
    head = 0
    while True:
        while head < len(queue):
            i = queue[head]
            head += 1
            inqueue[i] = 0
            d = dom[i]
            if not d:
                return None
            if not d & (d - 1):
                nd = ~d
                for p in peers[i]:
                    dp = dom[p]
                    if dp & d:
                        dp &= nd
                        if not dp:
                            return None
                        dom[p] = dp
                        if not inqueue[p]:
                            inqueue[p] = 1
                            queue.append(p)
            low_i = (d & -d).bit_length()
            for b in lt[i]:
                db = dom[b]
                keep = ~((1 << low_i) - 1)
                if db & ~keep:
                    db &= keep
                    if not db:
                        return None
                    dom[b] = db
                    if not inqueue[b]:
                        inqueue[b] = 1
                        queue.append(b)
            high_i = d.bit_length() - 1
            for a in gt[i]:
                da = dom[a]
                keep = (1 << high_i) - 1
                if da & ~keep:
                    da &= keep
                    if not da:
                        return None
                    dom[a] = da
                    if not inqueue[a]:
                        inqueue[a] = 1
                        queue.append(a)
        # Hidden singles: value with a single home in a unit.
        moved = False
        for unit in units:
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            hidden = once & ~twice
            if hidden:
                for i in unit:
                    d = dom[i]
                    hit = d & hidden
                    if hit and d & (d - 1):
                        if hit & (hit - 1):
                            return None
                        dom[i] = hit
                        moved = True
                        if not inqueue[i]:
                            inqueue[i] = 1
                            queue.append(i)
        if not moved:
            break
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
        result = solve(trial, peers, units, lt, gt, n, (best,))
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
        cells = n * n
        full = (1 << n) - 1
        dom = [0] * cells
        seed = []
        for i in range(cells):
            v = nums[pos]
            pos += 1
            if v:
                dom[i] = 1 << (v - 1)
                seed.append(i)
            else:
                dom[i] = full
        lt = [[] for _ in range(cells)]
        gt = [[] for _ in range(cells)]
        edges = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            a, b = r1 * n + c1, r2 * n + c2
            lt[a].append(b)
            gt[b].append(a)
            edges.append((a, b))
            seed.append(a)
            seed.append(b)
        lo = [0] * cells
        hi = [0] * cells
        for _ in range(n):
            moved = False
            for a, b in edges:
                if lo[b] < lo[a] + 1:
                    lo[b] = lo[a] + 1
                    moved = True
                if hi[a] < hi[b] + 1:
                    hi[a] = hi[b] + 1
                    moved = True
            if not moved:
                break
        for i in range(cells):
            if dom[i] & (dom[i] - 1):
                dom[i] &= ((1 << (n - hi[i])) - 1) & ~((1 << lo[i]) - 1)
        peers, units = layout(n)
        lt = [tuple(x) for x in lt]
        gt = [tuple(x) for x in gt]
        solved = solve(dom, peers, units, lt, gt, n, seed)
        for r in range(n):
            out.append(" ".join(
                STR[solved[r * n + c].bit_length()] for c in range(n)
            ))
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w") as handle:
        handle.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
    os._exit(0)
