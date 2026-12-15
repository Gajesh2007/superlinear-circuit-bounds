#!/usr/bin/env python3
"""Portable exact regression suite for paper2_elementary_p_lower_bound.tex.

Use Python 3.9 or later. No packages, input files or network access required.
Run all tests with python3 -B -W error verification/verify_paper2.py or give one
or more module names as arguments. Checks also run under -O and -OO.

The arithmetic uses integers or exact rationals, including integer comparisons
for powers and entropy. The code combines formal algebraic checks, exhaustive
small tensors and concrete finite graphs. The proof, not finite testing,
handles all dimensions, the large finite tables, the existence of a cheap
width under contradiction, and the asymptotic length quantifiers.
"""
import sys
import warnings


def verify_car():
    """Exact finite checks of the binary wire and exterior-operator identities.

    Tests cover complete sparse tensors (including implicit zeros) in the small
    instances listed in run(), plus exact rational width and selector arithmetic.
    The checks are examples of the general arguments. They do not enumerate
    arbitrary dimensions, bound a compactness parameter or evaluate large maps.
    No external data, floating point or assertions disabled by -O are used.
    """

    from collections import defaultdict
    from fractions import Fraction as F
    from itertools import product
    from math import ceil, comb


    def _require(test, *why):
        if not test:
            raise AssertionError(why)


    def _width(n):
        _require(n > 0, "invalid alphabet", n)
        return (n - 1).bit_length()


    def _toggle(support, entry):
        if entry in support:
            support.remove(entry)
        else:
            support.add(entry)


    def _glue(left, right):
        """Contract last and first coordinate of sparse F2 tensors."""
        by_key = defaultdict(list)
        for k, *tail in right:
            by_key[k].append(tuple(tail))
        result = set()
        for record in left:
            for tail in by_key[record[-1]]:
                _toggle(result, record[:-1] + tail)
        return result


    def _wire(n):
        return {(i, i) for i in range(n)}


    def _paths():
        count = 0
        for r in range(1, 33):
            # Force a nontrivial permutation of codes, zero out unused labels.
            d = 1 << _width(r)
            pin = {(i, d - i - 1) for i in range(r)}
            table = _glue(_glue(pin, _wire(d)), {(j, i) for i, j in pin})
            _require(table == _wire(r), "padded path", r)
            _require(_glue({(0,)}, _glue(table, {(0,)})) == {()}, "dummy pin", r)
            for s in range(1, 17):
                pairs = {(x * s + y, z * s + w) for x, z in table for y, w in _wire(s)}
                _require(pairs == _wire(r * s), "parallel concatenation", r, s)
                _require(_width(r * s) <= _width(r) + _width(s), "selector count")
                count += 1
        return count


    def _operate(state, i, insert):
        bit = 1 << i
        if state is None or bool(state & bit) == insert:
            return None
        return state ^ bit


    def _car():
        count = 0
        for q in range(1, 11):
            pop = [bin(t).count("1") for t in range(1 << q)]
            for i, j, a in product(range(q), range(q), range(1 << q)):
                out = defaultdict(int)
                binary = set()
                for first, second, create in ((i, j, True), (j, i, False)):
                    mid = _operate(a, first, create)
                    b = _operate(mid, second, not create)
                    if b is not None:
                        _toggle(binary, b)
                        parity = pop[a % (1 << first)] + pop[mid % (1 << second)]
                        out[b] += -1 if parity % 2 else 1
                nonzero = {b: w for b, w in out.items() if w}
                _require(binary == ({a} if i == j else set()), "binary CAR", q, i, j, a)
                _require(nonzero == ({a: 1} if i == j else {}), "signed CAR", q, i, j, a)
                count += 1
        return count


    def _level(q, b, binary):
        states = [x for x in range(1 << q) if bin(x).count("1") == b]
        _require(len(states) == comb(q, b), "level size")
        if binary:
            states = states[:1 << (len(states).bit_length() - 1)]
        return states


    def _relations(q, b, binary):
        """Contract all placements. External order is start, new, old, end."""
        states = _level(q, b, binary)
        r = len(states)
        results = []
        for sign in (1, -1):
            mid = _level(q, b + sign, False)
            # Build creation and deletion tables independently of _operate.
            left = {(a, i, c) for a, x in enumerate(states) for c, z in enumerate(mid)
                    for i in range(q) if z == x + sign * (1 << i) and x ^ z == 1 << i}
            right = {(c, i, a) for a, i, c in left}
            # Either marks together at A or B with a length-two auxiliary path,
            # marks across A and B with a path on the intermediate level, or
            # creation at the prescribed third site with one link on each level.
            local = _glue(left, right)
            base_path = _glue(_wire(r), _wire(r))
            cross = _glue(_glue(left, _wire(len(mid))), right)
            final = (_glue(_glue(_wire(r), left), right) if sign == 1
                     else _glue(left, _glue(right, _wire(r))))
            _require(_glue(local, base_path) == _glue(base_path, local) ==
                     cross == final == local, "site placement", q, b, sign)
            if sign == -1:
                local = {(a, j, i, z) for a, i, j, z in local}
            direct = set()
            names = {u: i for i, u in enumerate(states)}
            for a, x in enumerate(states):
                for i, j in product(range(q), repeat=2):
                    z = (_operate(_operate(x, i, True), j, False) if sign == 1
                         else _operate(_operate(x, j, False), i, True))
                    if z in names:
                        direct.add((a, i, j, names[z]))
            _require(direct == local, "operator entry", q, b, sign)
            results.append(local)
        _require(results[0] ^ results[1] == {(a, i, i, a) for a in range(r) for i in range(q)},
                 "network CAR", q, b, binary)
        return r, results


    def _sparse_rank(table, i, j):
        """Rank at a placement. Also reconstruct every row from its factorization."""
        columns = {}
        rows = defaultdict(int)
        for x, y, a, b in sorted(table):
            u = (a, x if i == 0 else -1, y if j == 0 else -1)
            v = (b, x if i == 1 else -1, y if j == 1 else -1)
            rows[u] ^= 1 << columns.setdefault(v, len(columns))
        basis = {}
        for row in rows.values():
            vector = row
            selected = []
            while vector:
                pivot = vector.bit_length() - 1
                basis.setdefault(pivot, vector)
                selected.append(pivot)
                vector ^= basis[pivot]
            recovered = 0
            for pivot in selected:
                recovered ^= basis[pivot]
            _require(recovered == row, "rank factorization")
        return len(basis)


    def _initial():
        return ((F(0), F(2)), (F(2), F(0)))


    def _clip(t):
        top, bottom = t
        diffs = [a - b for a, b in zip(top, bottom)]
        c = (min(diffs) + max(diffs)) / 2
        lo = tuple(min(a, b + c) for a, b in zip(top, bottom))
        hi = tuple(min(b, a - c) for a, b in zip(top, bottom))
        return c, ((lo, bottom), (top, hi))


    def _placements(t):
        return (sum(t[0]) - sum(t[1])) / 4, tuple((a - b) / 2 for a, b in t)


    def _tables():
        count = 0
        layer = [_initial()]
        for k in range(12):
            nxt = []
            for t in layer:
                a, b = t
                _require(a[0] == b[1] == 0, "diagonal")
                _require(a[1] + b[0] == F(4, 1 << k), "mixed difference")
                mean = (sum(a) + sum(b)) / 4
                _require(mean == F(1, 1 << k), "mean")
                sx, sy = _placements(t)
                _require(max(abs(sx), *map(abs, sy)) <= 1, "placement interval")
                for i, j in product(range(2), repeat=2):
                    _require(t[i][j] + (2*i-1)*sx + (2*j-1)*sy[i] == mean,
                             "final placements", t, i, j)
                c, children = _clip(t)
                _require(abs(c) <= 2, "split interval")
                for p, child in enumerate(children):
                    for i, j in product(range(2), repeat=2):
                        _require(child[i][j] <= t[i][j], "monotonicity")
                        _require(abs(child[i][j] - child[1-i][j]) <= 2 and
                                 abs(child[i][j] - child[i][1-j]) <= 2, "Lipschitz")
                        f = min if p == 0 else max
                        _require(child[0][j] - child[1][j] == f(a[j]-b[j], c), "clipping")
                    nxt.append(child)
                count += 1
            layer = nxt
        return count


    def _choose_level(m, c):
        q = 1 << m
        _require(abs(c) <= m, "requested shift")
        b = max(1, q >> (ceil(abs(c)) + 1))
        return b if c >= 0 else q - b


    def _levels():
        count = 0
        # On each plateau of ceil(abs(c)) check both extremal c values.
        for m in range(1, 12):
            q = 1 << m
            for k, orientation in product(range(m + 1), (1, -1)):
                b = _choose_level(m, orientation * F(k))
                _require(1 <= b < q, "level range")
                r = comb(q, b)
                for sign, ratio in ((1, F(q-b, b+1)), (-1, F(b, q-b+1))):
                    rb = comb(q, b + sign)
                    _require(F(rb, r) == ratio, "level ratio")
                    for endpoint in (k, max(0, k-1)):
                        x = sign * orientation * endpoint
                        _require(ratio <= F(2)**(x+2), "level bound", m, b, x)
                        a = r.bit_length() - 1
                        _require(_width(rb) - a <= x+4, "rounded width", m, b, x)
                    count += 1
        return count


    def _original_levels():
        """Original variable choice b=floor(Q^(1-|s|)) where m |s| >= 1.

        Q=2^m. For each fixed nonzero s, the test's size condition eventually
        holds. For zero use the middle level. Powers clear all fractional logs.
        """
        count = 0
        for m, den in product((8, 16, 23, 32, 64, 127), (1, 3, 7, 16, 31)):
            q = 1 << m
            for num in range(-den, den+1):
                if num and m*abs(num) < den:
                    continue
                if num:
                    target = 1 << (m*(den-abs(num)))
                    lo, hi = 0, q
                    while hi-lo > 1:
                        mid = (lo+hi)//2
                        if mid**den <= target:
                            lo = mid
                        else:
                            hi = mid
                    _require(lo**den <= target < (lo+1)**den, "floor of level")
                    b = lo if num > 0 else q-lo
                else:
                    b = q//2
                _require(1 <= b < q, "original level")
                for sign, ratio in ((1, F(q-b, b+1)), (-1, F(b, q-b+1))):
                    scale = F(2)**(m*sign*num)
                    _require(scale / 4**den <= ratio**den <= scale * 4**den,
                             "original level error above two bits", m, num, den, sign)
                count += 1
        return count


    def _extend(table, relation, r, column):
        """Contract a marked coordinate against an actual four-index CAR child."""
        by_old = defaultdict(list)
        for start, new, old, end in relation:
            by_old[old].append((start, new, end))
        result = set()
        for x, y, a, b in table:
            for start, new, end in by_old[y if column else x]:
                _toggle(result, (x if column else new, new if column else y,
                                 a*r + start, b*r + end))
        return result


    def _ordinary(table, r):
        return {(x, y, a*r + z, b*r + z) for x, y, a, b in table for z in range(r)}


    def _left_pad(table, before, suffix):
        """Insert an inactive left subtree before an active right suffix."""
        def add(a, z):
            return (a // suffix * before + z) * suffix + a % suffix
        return {(x, y, add(a, z), add(b, z)) for x, y, a, b in table for z in range(before)}


    def _tree(m, k, fixed):
        """Contract every branch recursively, verifying rank at all split choices.

        Fixed trees remove independent spare equalities from the stored support
        and count them in the transmitted widths. Variable trees retain one full
        auxiliary wire per internal node, also on leaves that never visit it.
        """
        q = 1 << m
        start = {(i, i, 0, 0) for i in range(q)}
        leaves = ranks = 0

        def visit(table, t, level, row, costs, spare):
            nonlocal leaves, ranks
            if level == k + 2:
                leaves += 1
                return table, 1, costs, 0
            c, children = _clip(t)
            sx, sy = _placements(t)
            shift = c / 2 if level < k else sx if level == k else sy[row]
            b = _choose_level(m, m*shift)
            r, relations = _relations(q, b, fixed)
            spare_here = q - _width(r) if fixed else 0
            standard = _width(r) + spare_here
            if level < k:
                old_ranks = [[_sparse_rank(table, i, j) for j in range(2)] for i in range(2)]
            branches = []
            for branch, relation in enumerate(relations):
                sign = 1 - 2*branch
                mid = comb(q, b + sign)
                moved = _width(mid) + spare_here
                child = _extend(table, relation, r, level == k + 1)
                if level < k:
                    # Local vs cross transmission are alternative realizations.
                    next_costs = [[0, 0], [0, 0]]
                    for i, j in product(range(2), repeat=2):
                        rank = _sparse_rank(child, i, j)
                        ranks += 1
                        _require(rank <= r * old_ranks[i][j], "same-site rank")
                        v = costs[i][j] + 2*standard
                        if i == branch:
                            _require(rank <= mid * old_ranks[1-i][j], "cross-site rank")
                            v = min(v, costs[1-i][j] + 2*moved)
                        _require(2*(_width(max(1, rank)) + spare + spare_here) <= v,
                                 "rank vs path capacity")
                        next_costs[i][j] = v
                    args = (children[branch], row, next_costs)
                elif level == k:
                    old = 1 - branch
                    args = (t, old, [v + standard + moved for v in costs[old]])
                else:
                    args = (t, row, costs[1-branch] + standard + moved)
                branches.append(visit(child, args[0], level+1, args[1], args[2],
                                      spare + spare_here))
            (left, u, lc, lu), (right, v, rc, rv) = branches
            if fixed:
                _require(u == v, "inconsistent fixed outputs")
                full = r * u
                result = left ^ right
                cost = max(lc, rc)
            else:
                full = r * u * v
                result = _ordinary(left, v) ^ _left_pad(right, u, v)
                cost = max(lc + 2*rv, rc + 2*lu)
            _require(result == _ordinary(table, full), "subtree identity", m, k, level)
            return result, full, cost, standard + lu + rv

        initial_costs = [[0, 2*m], [2*m, 0]]
        result, dim, cost, _ = visit(start, _initial(), 0, None, initial_costs, 0)
        _require(leaves == 1 << (k+2), "selector depth")
        _require(result == _ordinary(start, dim), "complete support")
        reduced = 1 << (dim.bit_length()-1)
        _require({p for p in result if max(p[2:]) < reduced} == _ordinary(start, reduced),
                 "binary restriction")
        width = (k+2)*q if fixed else dim.bit_length()-1
        rounding = 0 if fixed else 2*(leaves - 1) + 2
        _require(cost + 4*_width(leaves) <= 2*width + F(m, 1 << k) + 12*k + 16 + rounding,
                 "charged width", m, k, fixed, cost)
        return leaves, ranks


    def _square(h1, ell1, copies, h2, w, expected):
        """Evaluate widths affinely in X=2^(2^h2), without materializing X."""
        ell2 = 1 << h2
        k1 = (h1 + 2) << ell1
        k2 = h2 + 2  # coefficient of X
        _require(ell1 % (1 << h1) == 0, "integral first allowance")
        outer = copies * (2*k1 + (ell1 >> h1) + 8*h1 + 12)
        _require(outer <= ell2, "bundle of all possible BM fields fits")
        _require((copies*k1).bit_length() <= ell2 and (copies*ell1).bit_length() <= ell2
                 and w >= k2 + 1, "AB and CD residuals nonnegative")
        selector = copies * (h1+2) + h2+2
        terms = [
            (0, outer),                           # first square
            (0, copies * ell1),                   # MD
            (2*k2, (ell2 >> h2) + 8*h2 + 12),    # second square
            (2*w, -2*copies*k1),                  # residual AB
            (2*(w-k2), -2*copies*ell1),           # residual CD
            (0, 5*selector),                      # tree
        ]
        power, constant = map(sum, zip(*terms))
        _require(power == 4*w and -constant == expected, "symbolic saving", terms)
        _require((h1 == 0 and expected < 0) or (h1 > 0 and expected > 8192),
                 "square comparison")
        return expected


    def _integral_levels():
        """Rounded-up spare alphabets for the sharper square of the sharpened four-site CAR variant."""
        count = 0
        for m in (1, 2, 4, 8, 16):
            q = 1 << m
            v = q + m
            for c in range(-m, m + 1):
                y = 1 << abs(c)
                b, t = divmod(q + 1, y + 1)
                _require(1 <= b < q, "integral level")
                if abs(c) < m:
                    _require(1 <= t <= y, "strict remainder")
                    _require(2*q*(q-b) <= (2*q-1)*y*(b+1), "strict plus ratio")
                    _require(2*q*y*b <= (2*q-1)*(q-b+1), "strict minus ratio")
                else:
                    _require(t == 0 and b == 1, "endpoint level")
                if c < 0:
                    b = q-b
                r = comb(q, b)
                _require(2*r <= 1 << q, "binomial maximum")
                spare = ((1 << v) + r - 1) // r
                _require(r*(spare-1) < 1 << v <= r*spare, "spare ceiling")
                for sign in (-1, 1):
                    _require(comb(q, b+sign)*spare <= 1 << (v + sign*c),
                             "exact shifted edge", m, c, sign)
                if m <= 2:
                    # Contract the actual rounded-up spare alphabets, deleting
                    # unused endpoint codes only after both compositions.
                    _, children = _relations(q, b, False)
                    packed = set()
                    for child in children:
                        for a, i, j, z in child:
                            for s in range(spare):
                                start, end = a*spare + s, z*spare + s
                                if max(start, end) < 1 << v:
                                    _toggle(packed, (start, i, j, end))
                    target = {(a, i, i, a) for a in range(1 << v) for i in range(q)}
                    _require(packed == target, "rounded-up spare tensor", m, c)
                count += 1
        return count


    def _fractional_levels():
        """Test y=2^c for rational c, comparing powers to avoid approximation."""
        count = 0
        for m, den in product(range(1, 11), (1, 3, 8)):
            q = 1 << m
            for num in range(-m*den, m*den+1):
                y_power = F(2)**num
                lo, hi = 0, q+1
                while hi-lo > 1:
                    b = (lo+hi)//2
                    if b**den*y_power <= (q+1-b)**den:
                        lo = b
                    else:
                        hi = b
                b = min(q-1, lo)
                _require(1 <= b < q, "fractional level")
                _require(F(q-b, b+1)**den <= y_power, "fractional plus ratio")
                _require(F(b, q-b+1)**den * y_power <= 1, "fractional minus ratio")
                count += 1
        return count


    def _square_leaves(m, k):
        """Check affine width laws at both endpoints and every small branch."""
        _require(m >= 1 << k and (m & (m-1)) == 0, "dyadic length")
        v = (1 << m) + m
        data = {}
        for h in range(k+1):
            unit = m >> h
            n = 1 << h
            # The identities and inequalities are affine in a for fixed h,i,j.
            for a in (range(n) if k <= 6 else {0, n-1}):
                p, q = m - 2*unit*a, -m + 2*unit*(a+1)
                cx = unit * (n - 2*a - 1)
                _require(-q <= cx <= p and 2*cx == p-q, "midpoint")
                if h < k:
                    for child in (2*a, 2*a+1):
                        pair = (m-unit*child, -m+unit*(child+1))
                        _require(pair == ((cx, q) if child % 2 else (p, -cx)),
                                 "affine children")
                    continue
                for i, j in product(range(2), repeat=2):
                    cy = q if i else -p
                    _require(max(abs(cx), abs(cy)) <= m, "terminal shift")
                    through = k*v + ((0, p), (q, 0))[i][j]
                    x = (v, v+cx) if i else (v-cx, v)
                    y = (v, v+cy) if j else (v-cy, v)
                    _require(min(through, *x, *y) >= 0, "nonnegative lengths")
                    _require(2*through + sum(x) + sum(y) == 2*(k+2)*v+unit,
                             "square payload sum")
                    _require(y[1] <= v+m, "last edge")
                    data[a, i, j] = (through, x, y, cy)
        return data


    def _smaller_square():
        """Verify the optional smaller equal-width constant for the optional smaller equal-width square."""
        levels, fractional = _integral_levels(), _fractional_levels()
        m, k, copies = 16, 2, 63
        v = (1 << m) + m
        outer = _square_leaves(m, k)
        _require(len(outer) == 16, "outer leaf count")
        ys = {d[3] for d in outer.values()}
        _require(ys == {-16, -8, 0, 8, 16}, "Y shifts")
        for (a, i, j), (_, x, y, cy) in outer.items():
            other = outer[a, i, 1-j]
            _require((x, cy) == (other[1], other[3]), "X data need no Y choice")
            _require(y == ((v, v+cy) if j else (v-cy, v)), "Y data")
        # Two-copy selector check. A and B are indexed by (prefix pair, last
        # bits), C enforces equal prefixes, M checks last bits. Only A sends the
        # two packed Y shifts. Unused codes are rejected.
        encoded = {}
        for a, b in product(range(8), repeat=2):
            s, t = [outer[u//2, u % 2, 0][3] for u in (a, b)]
            encoded[a*8+b] = 5*(s//8+2) + (t//8+2)
        _require(set(encoded.values()) == set(range(25)), "Y code range")
        seen = 0
        for p, r, j, l in product(range(64), range(64), range(4), range(4)):
            received = [code for code in range(32)
                        if p == r and j == l and code == encoded[p] and code < 25]
            expected = [encoded[r]] if (p, j) == (r, l) else []
            _require(received == expected, "selector support")
            seen += len(received)
        _require(seen == 16**2, "selector uniqueness")
        k2 = 22
        m2 = 1 << k2
        v2 = (1 << m2) + m2
        _square_leaves(m2, k2)
        _require(copies*(v + m + 1) <= m2, "BM including last-bit selector")
        w = 32 << m2
        a = w - copies*(k+2)*v
        d = w - copies*m - (k2+2)*v2
        _require(min(a, d) >= 0, "demand residues")
        y_bits = _width(len(ys)**copies)
        _require(y_bits == 147, "63 compressed shifts")
        outer_cost = copies*(2*(k+2)*v + (m >> k) + 2*(k+1) + 2) + y_bits
        inner_cost = 2*(k2+2)*v2 + (m2 >> k2) + 3*(k2+2)
        used = outer_cost + copies*m + inner_cost + 2*(a+d)
        _require(4*w-used == 32, "smaller square saving")
        print(f"  Square | {levels} integral and {fractional} rational shifts, "
              f"{seen} two-copy selector labels, "
              "saving 32 at width 32*2^(2^22)")


    def run():
        """Run all finite checks, raising on any failure even with optimized Python."""
        paths, triples, plateaus, tables = _paths(), _car(), _levels(), _tables()
        original = _original_levels()
        print(f"  CAR | {paths} path products, {triples} binary and signed basis triples, "
              f"{plateaus} plateau bounds, {original} variable levels, {tables} clipping nodes")
        checked = 0
        for q in range(2, 9):
            for b, binary in product(range(1, q), (True, False)):
                _relations(q, b, binary)
                checked += 1
        trees = [(1, 0, False), (1, 1, False), (2, 0, False), (3, 0, False),
                 (1, 3, True), (2, 1, True), (2, 2, True), (2, 3, True), (3, 0, True)]
        leaves, ranks = map(sum, zip(*(_tree(*args) for args in trees)))
        print(f"  CAR | {checked} level networks, {len(trees)} full trees, "
              f"{leaves} leaves, {ranks} rank checks")
        savings = [_square(0, 64, 256, 75, 128, -6630),
                   _square(1, 128, 512, 140, 256, 13005),
                   _square(2, 128, 512, 141, 256, 22720)]
        print(f"  Square | symbolic savings bounds {savings} (baseline vs. two-step shifted settings)")
        _smaller_square()

    run()


def verify_motif():
    """Exact finite checks for the six-site cost argument and adaptive selector.

    Run with python3 -W error verification/verify_paper2.py motif, or call run(). Uses no floating
    point or external dependencies. Polynomial identities below hold formally.
    For large constants, every evaluated inequality has an exact lower bound
    over a whole orthant. The tensor contractions are finite worked examples,
    not exhaustive checks of all scales or a proof of the asymptotic result.
    See Sections 2--3 of paper2_elementary_p_lower_bound.tex.
    """

    from collections import Counter
    from fractions import Fraction as F
    from itertools import product
    from math import isqrt


    def need(condition, label):
        if not condition:
            raise ArithmeticError("six-site check failed: " + label)


    # Sparse Laurent polynomials over the rationals. Monomial keys are sorted
    # (name, exponent) pairs. An empty key denotes 1. Inversion is permitted
    # only on monomials, so cancellation cannot hide a variable denominator.
    class Poly:
        def __init__(self, terms):
            self.terms = {m: F(c) for m, c in terms.items() if c}

        @staticmethod
        def coerce(x):
            if isinstance(x, Poly):
                return x
            if not isinstance(x, (int, F)):
                raise TypeError(x)
            return Poly({(): x})

        def __neg__(self):
            return Poly({m: -c for m, c in self.terms.items()})

        def __add__(self, rhs):
            terms = self.terms.copy()
            for m, c in self.coerce(rhs).terms.items():
                terms[m] = terms.get(m, 0) + c
            return Poly(terms)

        __radd__ = __add__

        def __sub__(self, rhs):
            return self + (-self.coerce(rhs))

        def __rsub__(self, lhs):
            return (-self) + lhs

        def __mul__(self, rhs):
            terms = {}
            for m, a in self.terms.items():
                for n, b in self.coerce(rhs).terms.items():
                    exp = dict(m)
                    for key, e in n:
                        exp[key] = exp.get(key, 0) + e
                    t = tuple(sorted((key, e) for key, e in exp.items() if e))
                    terms[t] = terms.get(t, 0) + a * b
            return Poly(terms)

        __rmul__ = __mul__

        def __pow__(self, exponent):
            if not isinstance(exponent, int):
                raise TypeError(exponent)
            if exponent < 0:
                (m, c), = self.terms.items()
                return Poly({tuple((x, e * exponent) for x, e in m): c ** exponent})
            value = self.coerce(1)
            for _ in range(exponent):
                value *= self
            return value

        def __truediv__(self, rhs):
            return self * self.coerce(rhs) ** -1

        def __rtruediv__(self, lhs):
            return self ** -1 * lhs


    def symbols(names):
        return tuple(Poly({((name, 1),): 1}) for name in names.split())


    def formal_checks():
        seen = set()

        def same(label, lhs, rhs):
            error = Poly.coerce(lhs) - rhs
            need(not error.terms, label + " " + repr(error.terms))
            need(label not in seen, "distinct checks")
            seen.add(label)

        ac, bc, u, v, cm, cn, dm, dn = symbols("ac bc U V cm cn dm dn")
        x, y, d, kappa, theta = symbols("x y d kappa theta")
        r = F(1, 3)
        a = ac + bc
        demand = 3 * x ** 2 + y ** 2
        w, radius = a * x + d * y, r * a ** 2 + d ** 2
        p = r * (ac ** 2 + bc ** 2) + (cm ** 2 + cn ** 2 + dm ** 2 + dn ** 2) / 2
        same("demand Cauchy slack", radius * demand - w ** 2,
             r * (a * y - 3 * d * x) ** 2)
        same("near equality for unit demands",
             3 * (a / 3 - w * x) ** 2 + (d - w * y) ** 2,
             radius - w ** 2 + (demand - 1) * w ** 2)
        path_slack = sum((s - t) ** 2 + (s + t) ** 2 - d ** 2
                         for s, t in [(cm, dm), (cn, dn)]) / 2
        same("supply Cauchy slack", 2 * p - radius, r * (ac - bc) ** 2 + path_slack)
        same("nonnegative path-min slack", (cm + dm) ** 2 - d ** 2 - (cm + dm - d) ** 2,
             2 * d * (cm + dm - d))
        q = (r + theta * (kappa - 1), theta, F(1, 2) - theta * kappa, F(1, 2))
        mass = tuple(qi for qi in q for _ in range(2))
        for layout, indices in enumerate(((0, 2, 4, 7), (1, 3, 5, 6))):
            same("layout mass " + str(layout), sum(mass[i] for i in indices), 1 + r)
        prices = (ac, bc, u, v, cm, cn, dm, dn)
        derivative = u ** 2 + v ** 2 - (1 - kappa) * (ac ** 2 + bc ** 2) - kappa * (cm ** 2 + cn ** 2)
        same("all-price perturbation", sum(qi * l ** 2 for qi, l in zip(mass, prices)),
             p + theta * derivative)
        T = u ** 2 + v ** 2 - a ** 2 / 2
        same("sum and imbalance", 2 * T, (u + v - a) * (u + v + a) + (u - v) ** 2)
        same("distance to ideal", (u - a / 2) ** 2 + (v - a / 2) ** 2, T + a * (a - u - v))
        ideal = (a / 2, a / 2, u, v, d / 2, d / 2, d / 2, d / 2)
        same("ideal derivative", sum(qi * l ** 2 for qi, l in zip(mass, ideal)),
             radius / 2 + theta * (T + kappa * (a ** 2 - d ** 2) / 2))

        # Independent of the concrete square, check the four 1/16 charges
        # when a single conditional inner call replaces an entire BM bundle.
        L, m, v0, v1, b, cost, eps, common = symbols("L m v0 v1 b cost eps common")
        same("common CD padding", cost + d * v1 + d * (common - v1), cost + d * common)
        same("BM replace, no second BM charge",
             cost - a * b / 2 + (a / 2 + eps) * b + d * v1,
             cost + eps * b + d * v1)
        unit = d * L * m / 16
        bound = (L * a * v0 + unit) + unit + (d * v1 + unit + unit) + 8 * unit
        same("four error budgets", bound, a * L * v0 + d * v1 + 3 * d * L * m / 4)
        same("strict positive gain when dLm>0", a * L * v0 + d * (v1 + L * m) - bound,
             d * L * m / 4)
        same("a zero path", d - d / 2, d / 2)
        same("d zero path", a - (u + v), (ac - u) + (bc - v))

        # Exact two-square calculation for all eight selector edges.
        width, k1, k2 = symbols("W k1 k2")
        selector = 512 * 3 + 142
        first = 512 * (2 * k1 + 84) + 2 * (width - 512 * k1) + 4 * selector
        second = 65536 + 2 * k2 + 1133 + 2 * (width - 65536 - k2) + 4 * selector
        same("ideal two-square gain", (a + d) * width - (a * first + d * second) / 2,
             (57691 * d - 49720 * a) / 2)
        same("all selectors included", first + second, 4 * width - 7971)
        need((57691 - 49720 * F(17, 16)) / 2 > 2000, "ideal saving")
        need(512 * (6 * 2 ** 128 + 84) <= 2 ** 140, "provisional BM upper bound")
        need(512 * 3 * 2 ** 128 <= 256 * 2 ** 140, "first reserve")
        need(65536 <= (256 - 142) * 2 ** 140, "second reserve")
        need(2 ** 140 + 2 * selector < 2 ** 141, "AM+BN smaller than both classes")
        need(512 * (128 + 4) < 2 ** 17, "AM-BN branch imbalance")
        ja, jb = symbols("JA JB")
        same("ideal sum bound", (u + v - a) * (u + v + a), 2 * T - (u - v) ** 2)
        same("weighted price error", (u - a / 2) * ja + (v - a / 2) * jb,
             ((u + v - a) * (ja + jb) + (u - v) * (ja - jb)) / 2)

        # v,c are charged vectors. The normalizing factor in the multiplier
        # cancels after squaring. Use unnormalized l_e=v_e/q_e in this check.
        old = symbols("v0 v1 v2 v3 v4 v5 v6 v7")
        new = symbols("c0 c1 c2 c3 c4 c5 c6 c7")
        q8 = symbols("q0 q1 q2 q3 q4 q5 q6 q7")
        norm2 = lambda vec: sum(value ** 2 / qi for value, qi in zip(vec, q8))
        dual = [value / qi for value, qi in zip(old, q8)]
        same("weighted norm dual", sum(qi * l ** 2 for qi, l in zip(q8, dual)), norm2(old))
        same("adaptive step", norm2([i + j for i, j in zip(old, new)]),
             norm2(old) + 2 * sum(l * c for l, c in zip(dual, new)) + norm2(new))
        i, R, B, t0, t1 = symbols("i R B sqrt_i sqrt_ip1")
        # t0^2=i and t1^2=i+1. The explicit remainder vanishes under those substitutions.
        slack = ((i + 1) * R + B * t1) ** 2 - ((i * R + B * t0) ** 2 + 2 * R * (i * R + B * t0) + B ** 2)
        same("square root induction", slack,
             R ** 2 + 2 * (i + 1) * R * B * (t1 - t0) + B ** 2 * (t1 ** 2 - t0 ** 2 - 1))
        z, h2, h3, tm = symbols("z Rprime2 Hprime tM")
        same("absorb linear term in final energy",
             (h3 - h2) * (h3 * z ** 2 - h2 * (z + tm) ** 2) + h3 * h2 * tm ** 2,
             ((h3 - h2) * z - h2 * tm) ** 2)
        return len(seen)


    def explicit_bounds():
        # For W >= 2^180 and X=k/W >= 1. Divide by a positive monomial
        # whose powers dominate those of every negative term. The negatives
        # then have largest magnitude at the lower corner. Discard other
        # positives, making the computed lower bound conservative.
        W, X = symbols("W X")
        lower = {"W": F(2 ** 180), "X": F(1)}
        k = W * X
        m, h = 2 ** 176, 176
        need(m == 2 ** h and 180 <= 2 ** 140 + 8 <= m, "W and k lower bounds")
        eta, kappa, nu = F(1, 2 ** 160), F(1, 2 ** 144), k ** -4
        sqrt_kappa = F(1, 2 ** 72)
        need(sqrt_kappa ** 2 == kappa, "sqrt kappa")
        theta, root = nu ** 2 / 4, nu / 2
        g = theta * eta
        M = 2 ** 16 * k ** 16 * W / eta
        t = 2 ** 14 / (theta ** 3 * eta ** 2)
        dmin = F(2, 17)
        need(not (root ** 2 - theta).terms, "sqrt theta")
        need(not ((16 / root) ** 2 / t - (g / 8) ** 2).terms, "tree length")
        for x in (M, t, M * eta / 16, M * eta / (16 * k), M / 32, M / (256 * W)):
            (mon, coefficient), = x.terms.items()
            # Substitute X=k/W, checking that the powers of k and W are integral
            # and nonnegative separately. X itself need not be an integer.
            p = dict(mon)
            need(coefficient.denominator == 1 and p.get("X", 0) >= 0
                 and p.get("W", 0) - p.get("X", 0) >= 0, "integral menus")
        need((1 - F(16, 17) ** 2) / (2 * 8 ** 2) > F(1, 2048), "large a ratio")
        margins = {
            "small kappa": 1 - kappa,
            "positive masses": F(1, 3) - 2 * theta,
            "fixed comparison length": k - m,
            "AB eligibility": (eta / 3 - nu) / 2 - eta / 16,
            "CD eligibility": (eta / 2 - nu) / 2 - eta / 16,
            "AB alternative saving": eta / 4 - 4 * nu,
            "AB substitution margin": eta ** 2 / 64 - nu,
            "MN lifting error": eta * m / 2 - 4 * nu * k - 2 * (8 * h + 13) - 3 * (h + 2),
            "MN substitution margin": eta ** 2 * m / (32 * k) - nu,
            "ideal price proximity": 4 * kappa - 2 * kappa - 2 * eta,
            "direct CD fit": (dmin - nu) / 2 - F(1, 32),
            "direct CD saving": dmin / 8 - 2 * sqrt_kappa - 3 * nu,
            "direct CD margin": dmin / 256 - nu,
            "equal gadget eligibility": dmin / 24 - nu / 2 - F(1, 256),
            "ideal two-square AM+BN error": 9 - 68 * kappa * 2 ** 141 - 2 * sqrt_kappa * 2 ** 17,
            "ideal two-square other price error": 1 - 8 * W * nu,
            "ideal two-square gain remains": 2000 * dmin - 10 - 1,
            "equal gadget substitution margin": 1 / (256 * W) - nu,
            "a,d small derivative": 1 - 3 * (F(1, 48) + nu ** 2) - eta,
            "a large derivative": kappa / 2048 - 3 * eta - 16 * nu,
            "d large derivative": kappa - 16 * nu - eta,
            "complement gap": nu ** 2 / 2 - 2 * g,
            "cost rounding": M * root * g - 16,
            "single-square width reserve": 2 * k - 2 * m - (8 * h + 13) - 8 * (h + 2),
        }
        for label, expr in margins.items():
            terms = Poly.coerce(expr).terms
            need(all(key in lower for mon in terms for key, _ in mon),
                 "known orthant variables")
            for lead, coeff in terms.items():
                if coeff <= 0:
                    continue
                bound = coeff
                for mon, neg in terms.items():
                    if neg >= 0:
                        continue
                    ratio = F(1)
                    for key, minimum in lower.items():
                        diff = dict(mon).get(key, 0) - dict(lead).get(key, 0)
                        if diff > 0:
                            break
                        ratio *= minimum ** diff
                    else:
                        bound += neg * ratio
                        continue
                    break
                else:
                    if bound > 0:
                        break
            else:
                raise ArithmeticError("could not certify positive margin " + label)
        return len(margins)


    def bits(n):
        return product((0, 1), repeat=n)


    def gate(branch, a, c):
        # Over F2, [a=0]+[c=0]+[a=c]=1. All three terms fire at (0,0).
        return (a == 0, c == 0, a == c)[branch]


    def bundle_test():
        """Two outer CM choices, then one joint inner call with common CD width.

        This small test checks the bundling operation by elementary paths with
        exact nontrivial F2 cancellation. The cost improvement comes from the
        mathematical square lemma. No small-width improvement is assumed here.
        """
        L = 2
        outer = []
        for branch in range(3):
            terms = []
            # AB via C. CM via A (branch 0) or B (branches 1 and 2), then MD.
            # In the latter case defer the BM connection, leaving both legs open.
            for ac, bc, cx, xm, md in bits(5):
                if ac != bc or not gate(branch, ac, cx):
                    continue
                if branch == 0:
                    if cx == xm == md:
                        terms.append(((ac, bc, cx, md), (), ()))
                elif xm == md:
                    terms.append(((ac, bc, cx, md), (cx,), (xm,)))
            outer.append(terms)
        inner = {}
        for u in range(L + 1):
            table = Counter()
            # Route all u BM bits together via B,N,X,M, with X=C or D.
            # Choose X by parity at M. Pad the u auxiliary CD bits via N
            # to the common length L, using the direct C,M,D path for surplus.
            for flag in (0, 1):
                for raw in bits(3 * u + 2 * L):
                    bn, nx, xm = raw[:u], raw[u:2 * u], raw[2 * u:3 * u]
                    ce, ed = raw[3 * u:3 * u + L], raw[3 * u + L:]
                    if bn != nx or nx != xm or sum(xm) % 2 != flag:
                        continue
                    if ce[:u] != ed[:u] or ce[u:] != ed[u:]:
                        continue
                    table[bn, xm, ce, ed] += 1
            expected = Counter((bm, bm, aux, aux) for bm in bits(u) for aux in bits(L))
            need(table == expected, "inner common-width call")
            inner[u] = table
        output = Counter()
        for choice in product(range(3), repeat=L):
            for rows in product(*(outer[j] for j in choice)):
                exterior = sum((r[0] for r in rows), ())
                B = sum((r[1] for r in rows), ())
                M = sum((r[2] for r in rows), ())
                for (b, m, c, d), count in inner[len(B)].items():
                    if (B, M) == (b, m):
                        output[exterior + c + d] += count
        for row in bits(6 * L):
            expected = row[:4 * L:2] == row[1:4 * L:2] and row[4 * L:5 * L] == row[5 * L:]
            need(output[row] % 2 == expected, "bundled boundary")
        need(max(output.values()) == 3 ** L, "bundled cancellation")
        return 2 ** (6 * L)


    def baseline_test():
        # Temporary zero-mass pair omitted in the first loop. This checks
        # the equality predicate as well as both choices of the minimizing path.
        instances = 0
        for ac, bc, cm, cn, dm, dn in product(range(4), repeat=6):
            a, d = ac + bc, min(cm + dm, cn + dn)
            radius = a * a + 3 * d * d
            bound = 2 * (ac * ac + bc * bc) + 3 * (cm * cm + cn * cn + dm * dm + dn * dn)
            need(radius <= bound and (radius == bound) == (ac == bc and cm == cn == dm == dn),
                 "path equality locus")
            for x, y in product(range(4), repeat=2):
                if x == y == 0:
                    continue
                value = 3 * (a * x + d * y) ** 2
                rhs = radius * (3 * x * x + y * y)
                need(value <= rhs and (value == rhs) == (a * y == 3 * d * x), "demand equality locus")
                instances += 1
        # Exhaust the remaining equality implications on a bounded nonnegative
        # price grid. The formal estimates, not the grid, give the uniform gap.
        flags = set()
        for a, d, u, v in product(range(8), repeat=4):
            if a == d == u == v == 0:
                continue
            if u + v < a:  # AM+BN shortcut excluded by the two first options.
                continue
            if d > 0 and 2 * u == 2 * v == a:  # Strict ideal improvement.
                continue
            T2 = 2 * (u * u + v * v) - a * a
            need(T2 >= 0 and (d == 0 or T2 > 0), "T on equality")
            need(T2 * 64 + a * a - d * d > 0, "finite-grid positive derivative")
            flags.add((a == 0, d == 0))
            instances += 1
        need(len(flags) == 4, "zero-price corners")
        return instances


    def direction_test():
        # m=sqrt(3a^2+b^2); every floor, ceiling and strict test is integral.
        count = 0
        boundary = 0
        for M, t in product((1, 2, 3, 7, 16, 31), (1, 2, 7)):
            for a, b in product(range(24), repeat=2):
                m2 = 3 * a * a + b * b
                if m2 == 0:
                    continue
                u, v = (isqrt((M * c) ** 2 // m2) + 1 for c in (a, b))
                for demand, rounded in ((a, u), (b, v)):
                    need((rounded - 1) ** 2 * m2 <= (M * demand) ** 2 < rounded ** 2 * m2,
                         "strict integer margin")
                    boundary += int((rounded - 1) ** 2 * m2 == (M * demand) ** 2)
                need(3 * (u - 1) ** 2 + (v - 1) ** 2 <= M ** 2 < 3 * u * u + v * v,
                     "attainable half-open demand cell")
                repeats = isqrt(m2 - 1) // (t * M) + 1
                need(((repeats - 1) * t * M) ** 2 < m2 <= (repeats * t * M) ** 2,
                     "tree count")
                need(repeats * t * u >= a and repeats * t * v >= b, "pinned surplus")
                count += 1
        need(boundary > 0, "directions on cell boundaries")
        return count


    EDGES = ("AC", "BC", "AM", "BN", "CM", "CN", "DM", "DN")
    MASSES = (F(1, 24),) * 4 + (F(5, 8),) * 4
    ZERO = (0,) * 8
    SCALE = 254


    def plus(a, b):
        return tuple(i + j for i, j in zip(a, b))


    def inner_product(a, b):
        return sum(i * j / q for i, j, q in zip(a, b, MASSES))


    def middle(label):
        return "M" if label in ("P0", "Q0", "U0") else "N"


    def payload(label):
        # x=0, y=1 and M=254 imply demand widths (1,255). Route the
        # first 254 CD bits in two identical 127-bit blocks via M and N.
        # The remaining CD bit takes a path chosen by the branch.
        m = int(middle(label) == "M")
        return (1, 1, 0, 0, 127 + m, 128 - m, 127 + m, 128 - m)


    def children(v):
        # At v=0, split AB by its bit. After that, a charged-load comparison
        # chooses the three-term XOR on (A,C) or the sole unconditional route.
        if v == ZERO:
            return ("P0", "P1")
        if v[4] > v[5]:
            return ("Q0", "Q1", "Q2")
        return ("U0",)


    def charged(label, n):
        return tuple(b + n for b in payload(label))


    def generate_tree(v=ZERO, labels=(), code=""):
        if len(labels) == 2:
            yield code, labels, v
            return
        options = children(v)
        size = (len(options) - 1).bit_length()
        for i, label in enumerate(options):
            new_code = format(i, "0%db" % size) if size else ""
            c = charged(label, size)
            nv = plus(v, c)
            # This particular direction already has norm slack for each step.
            # It illustrates the adaptive accounting, not the whole unit curve.
            cap = F(7, 4) * SCALE ** 2
            need(inner_product(c, c) < cap, "toy step squared norm")
            need(inner_product(v, c) ** 2 <= inner_product(v, v) * cap, "toy dual cost")
            need(inner_product(nv, nv) < cap * (len(labels) + 1) ** 2, "toy prefix cost")
            yield from generate_tree(nv, labels + (label,), code + new_code)


    def decode(code, repeats):
        labels = []
        cursor = 0
        for _ in range(repeats):
            v = ZERO
            for _ in range(2):
                options = children(v)
                size = (len(options) - 1).bit_length()
                if cursor + size > len(code):
                    return None
                i = int(code[cursor:cursor + size] or "0", 2)
                cursor += size
                if i >= len(options):
                    return None
                label = options[i]
                v = plus(v, charged(label, size))
                labels.append(label)
        return tuple(labels) if cursor == len(code) else None


    def totals(word, labels):
        widths = ZERO
        for label in labels:
            widths = plus(widths, payload(label))
        return (len(word),) + widths


    def active_tensor(label):
        # Enumerate all assignments of active ports. The AC,BC legs meet at C,
        # which can also test the selector's condition on A,C. M or N checks
        # the chosen CD path. Unused or pinned zero-width fields need no labels.
        accepted = []
        for a, b, c, d, ac, bc, cx, dx in bits(8):
            if (a, b, c, d) != (ac, bc, cx, dx):
                continue
            if ac != bc or cx != dx:
                continue
            if label[0] == "P" and ac != int(label[1]):
                continue
            if label[0] == "Q" and not gate(int(label[1]), ac, c):
                continue
            need(label[0] in "PQU", "known local map")
            accepted.append((a, b, c, d))
        return accepted


    def fields_test(word, labels, ext, index):
        """Pack eight fields and independently parse them at every vertex.

        Selector bits are least significant, with their length supplied by the
        public index. Give passive CD blocks distinct nonzero values to expose
        accidental changes in cursor order. Passive block correctness in general
        follows by tensoring the one-bit route tested in selector_test().
        """
        s = index[0]
        fields = [int(word or "0", 2)] * 8
        shifts = [s] * 8
        ports = []
        for i, (label, (a, b, c, d)) in enumerate(zip(labels, ext)):
            fixed_m, fixed_n = 1 << (2 * i), 1 << (2 * i + 1)
            use_m = middle(label) == "M"
            block = (a, b, 0, 0,
                     fixed_m + ((c if use_m else 0) << 127),
                     fixed_n + ((c if not use_m else 0) << 127),
                     fixed_m + ((d if use_m else 0) << 127),
                     fixed_n + ((d if not use_m else 0) << 127))
            for edge, width in enumerate(payload(label)):
                need(0 <= block[edge] < 1 << width, "payload fits")
                fields[edge] |= block[edge] << shifts[edge]
                shifts[edge] += width
            fixed = (fixed_m, fixed_n)
            ports.append(dict(A=a, B=b, C=fixed + (c,), D=fixed + (d,)))
        need(shifts == [s + w for w in index[1:]], "packed field lengths")

        def role_ok(role, data):
            loc = {i: data[i] for i, edge in enumerate(EDGES) if role in edge}
            common = {value & ((1 << s) - 1) for value in loc.values()}
            if len(common) != 1:
                return False
            code = format(common.pop(), "0%db" % s) if s else ""
            seq = decode(code, len(ports) // 2)
            if seq is None or totals(code, seq) != index:
                return False
            used = {i: 0 for i in loc}
            for label, obs in zip(seq, ports):
                part = {}
                for i in loc:
                    w = payload(label)[i]
                    part[i] = (loc[i] >> (s + used[i])) & ((1 << w) - 1)
                    used[i] += w
                if role == "A" and part[0] != obs["A"]:
                    return False
                if role == "B" and part[1] != obs["B"]:
                    return False
                if role == "M" and part[4] != part[6]:
                    return False
                if role == "N" and part[5] != part[7]:
                    return False
                if role in "CD":
                    offset = 4 if role == "C" else 6
                    mask = (1 << 127) - 1
                    fixed = (part[offset] & mask, part[offset + 1] & mask)
                    active = part[offset + (middle(label) == "N")] >> 127
                    if fixed + (active,) != obs[role]:
                        return False
                    if role == "C":
                        if part[0] != part[1]:
                            return False
                        if label[0] == "P" and part[0] != int(label[1]):
                            return False
                        if label[0] == "Q" and not gate(int(label[1]), part[0], active):
                            return False
            return all(total == index[i + 1] for i, total in used.items())

        need(all(role_ok(role, fields) for role in "ABCDMN"), "cursor and local map")
        # A selector inconsistency and two nontrivial payload errors must fail.
        for edge, pos in ((2, 0), (0, s), (5, s + index[6] - 1)):
            damaged = fields.copy()
            damaged[edge] ^= 1 << pos
            need(not all(role_ok(role, damaged) for role in "ABCDMN"), "malformed field")


    def selector_test():
        # Every selector bit is copied on each of the eight edges. A collapsed
        # edge in either layout is summed inside its new host, preserving both
        # endpoint checks. Enumerate all binary edge-label assignments.
        for hosts, internal in [("ABCDMN", set()), ("ABADAD", {0, 2, 4, 7}), ("ABBDDB", {1, 3, 5, 6})]:
            site = dict(zip("ABCDMN", hosts))
            hidden = {i for i, (x, y) in enumerate(EDGES) if site[x] == site[y]}
            need(hidden == internal, "layout hidden edges")
            contributions = Counter()
            for z in bits(8):
                if all(len({z[i] for i, edge in enumerate(EDGES) if v in edge}) == 1 for v in site):
                    contributions[tuple(z[i] for i in range(8) if i not in hidden)] += 1
            expected = Counter((b,) * (8 - len(hidden)) for b in (0, 1))
            need(contributions == expected, "common selector after placement")

        # Each passive CD bit goes through one two-segment equality route.
        # Summing one bit, then taking tensor powers, checks the passive part
        # without pretending to enumerate 2^254 strings.
        for c, d in bits(2):
            route = sum(int(c == i and i == j and j == d) for i, j in bits(2))
            need(route == int(c == d), "common bit path, including pins")

        leaves = list(generate_tree())
        codes = [entry[0] for entry in leaves]
        need(set(codes) == {"000", "001", "010", "1"}, "adaptive leaf strings")
        need(all(i == j or not v.startswith(u) for i, u in enumerate(codes)
                 for j, v in enumerate(codes)), "prefix freedom")
        repeats = 2
        expected = {}
        groups = Counter()
        for bundle in product(leaves, repeat=repeats):
            word = "".join(item[0] for item in bundle)
            labels = sum((item[1] for item in bundle), ())
            need(word not in expected, "distinct repeat codes")
            idx = totals(word, labels)
            need(len(idx) == 9, "nine public totals")
            expected[word] = (idx, labels)
            groups[idx] += 1
            v = tuple(sum(item[2][i] for item in bundle) for i in range(8))
            need(v == tuple(idx[0] + p for p in idx[1:]), "actual selector charge")
            need(inner_product(v, v) <= F(7, 4) * (2 * repeats * SCALE) ** 2, "repeated charged energy")
        need(len(groups) > 1 and max(groups.values()) > 1, "group collisions")
        need(len({idx[1:] for idx in groups}) > 1, "varying payload totals")

        # Check every word up to one digit beyond maximum length, including
        # truncations, an unused ternary codeword and trailing junk.
        accepted = {}
        invalid = 0
        for length in range(2 + max(map(len, expected))):
            for digits in bits(length):
                word = "".join(map(str, digits))
                labels = decode(word, repeats)
                if labels is None:
                    invalid += 1
                else:
                    accepted[word] = (totals(word, labels), labels)
        need(accepted == expected and invalid > 0, "exact selector decoding")

        # Reconstruct the grouped sum independently of the forward choices.
        # Deliberately include impossible index tuples. Only tuples validated
        # by the common decoded code can contribute.
        possible = set(groups)
        for idx in groups:
            for j in range(9):
                possible.add(idx[:j] + (idx[j] + 1,) + idx[j + 1:])
        components = {label: active_tensor(label) for _, labels, _ in leaves for label in labels}
        tensor = Counter()
        seen = Counter()
        for index in possible:
            length = index[0]
            for digits in bits(length):
                word = "".join(map(str, digits))
                labels = decode(word, repeats)
                if labels is None or totals(word, labels) != index:
                    continue
                seen[word] += 1
                for ext in product(*(components[label] for label in labels)):
                    fields_test(word, labels, ext, index)
                    tensor[sum(ext, ())] += 1
        need(seen == Counter(expected.keys()), "unique grouped occurrences")
        for row in bits(8 * repeats):
            need(tensor[row] % 2 == (row[::2] == row[1::2]), "adaptive product identity")
        need(max(tensor.values()) == 3 ** repeats, "genuine mod-2 cancellation")
        return len(groups), len(seen), 2 ** (8 * repeats)


    def run():
        identities, margins = formal_checks(), explicit_bounds()
        prices, bundles = baseline_test(), bundle_test()
        directions = direction_test()
        groups, sequences, assignments = selector_test()
        print("Motif | %d polynomial identities, %d certified margins, %d price cases, "
              "%d bundled boundaries" % (identities, margins, prices, bundles))
        print("Adaptive tree | %d direction tests, %d sequences in %d groups, "
              "%d active boundaries" % (directions, sequences, groups, assignments))

    run()


def verify_nested():
    """End-to-end six-party composition of three genuine CAR squares.

    The first two squares have one-bit marks and independent branch choices.
    We pin the common spare bits at the outer ends. The remaining BM legs have
    widths 0 or 1, conditional on those choices. We apply one more square to
    the *joint* width and expose four extra CD bits in every branch. The tests
    verify array equality, including each separate placement, not a strict
    saving at this tiny scale. Everything is finite and over F2.
    """

    from collections import Counter, defaultdict
    from itertools import product, combinations


    def need(test, reason):
        if not test:
            raise ArithmeticError("nested square: " + reason)


    def tensor(names, entries):
        names = tuple(names)
        rows = set()
        for row in entries:
            z = tuple(row)
            need(len(z) == len(names), "entry arity")
            rows.symmetric_difference_update((z,))
        need(len(set(names)) == len(names), "distinct incidences")
        return names, rows


    def join(left, right):
        """Multiply and sum over all common, binary-incidence arguments."""
        p, a = left
        q, b = right
        common = tuple(x for x in p if x in q)
        left_out = tuple(x for x in p if x not in q)
        right_out = tuple(x for x in q if x not in p)

        def project(index, keys):
            positions = tuple(index.index(k) for k in keys)
            return lambda row: tuple(row[i] for i in positions)

        left_key = project(p, common)
        right_key = project(q, common)
        left_data = project(p, left_out)
        right_data = project(q, right_out)
        lookup = defaultdict(list)
        for row in b:
            lookup[right_key(row)].append(right_data(row))
        entries = set()
        for row in a:
            x = left_data(row)
            for y in lookup[left_key(row)]:
                entries.symmetric_difference_update((x + y,))
        return left_out + right_out, entries


    def contract(arrays):
        pool = list(arrays)
        while len(pool) > 1:
            # This ordering affects runtime only. Contract cheap linked pairs first.
            def key(ij):
                i, j = ij
                (a, u), (b, v) = pool[i], pool[j]
                overlap = len(set(a).intersection(b))
                return not overlap, len(u) * len(v) // (1 << overlap), -overlap, i, j

            i, j = min(combinations(range(len(pool)), 2), key=key)
            pool.append(join(pool.pop(j), pool.pop(i)))
        return pool[0]


    def branch(outer, inner, flips):
        nodes = defaultdict(list)
        boundary = defaultdict(list)
        bm = []
        number = 0

        def field():
            nonlocal number
            number += 1
            return number

        def add(site, names, rows):
            nodes[site].append(tensor(names, rows))

        def path(site, i, j, size):
            add(site, (i, j), ((v, v) for v in range(size)))

        def mark(X, Y, U, m, b, choose, alpha, beta, i, j, temp=False):
            # For one square mark, implement the two orders separately.
            # X owns input alpha, Y owns output beta, U owns new mark i.
            # The old mark j belongs to X for L_i D_j and to Y for D_j L_i.
            size = 1 << m
            states = [x for x in range(1 << size) if bin(x).count("1") == b][:size]
            need(len(states) == size, "chosen end subspace")
            low, high = [], []
            for idx, state in enumerate(states):
                for c in range(size):
                    if (state >> c) & 1:
                        low.append((idx, c, state ^ (1 << c)))
                    else:
                        high.append((idx, c, state ^ (1 << c)))
            middle = field()
            if choose == 0:
                # X deletes j, U inserts i. beta goes over UY.
                add(X, (alpha, j, middle), low)
                if temp:
                    # Y=B receives beta internally from its original output.
                    # The copy of beta needed at M will be attached later.
                    end = field()
                    bm.append((beta, end))
                else:
                    end = beta
                add(U, (end, i, middle), low)
            else:
                # U inserts i, Y deletes j. alpha goes over XU.
                if temp:
                    need(size == 2 and b == 1 and {row[2] for row in high} == {3},
                         "the zero-bit provisional edge is a singleton")
                    add(U, (alpha, i), (row[:2] for row in high))
                    add(Y, (beta, j), (row[:2] for row in high))
                else:
                    add(U, (alpha, i, middle), high)
                    add(Y, (beta, j, middle), high)

        def square(X, Y, U, V, m, levels, choice, xx, yy, marks, temp=False):
            j, k = field(), field()
            mark(X, Y, U, m, levels[0], choice[0], xx[0], yy[0], marks[0], j)
            mark(X, Y, V, m, levels[1], choice[1], xx[1], yy[1], marks[1], k, temp)
            x, y = (X, Y)[choice[0]], (X, Y)[choice[1]]
            if x == y:
                path(x, j, k, 1 << m)
            else:
                # Carry the old identity through U. There is no direct XY edge.
                l, r = field(), field()
                path(x, j, l, 1 << m)
                path(U, l, r, 1 << m)
                path(y, k, r, 1 << m)

        def expose(site, size):
            leg, visible = field(), field()
            boundary[site].append(visible)
            path(site, leg, visible, size)
            return leg

        for pair in (outer[:2], outer[2:]):
            x = (expose("A", 2), expose("A", 2))
            y = (expose("B", 2), expose("B", 2))
            # The M mark is sent to D. C keeps its mark.
            i, l = expose("C", 2), expose("D", 2)
            mid = field()
            path("M", mid, l, 2)
            square("A", "B", "C", "M", 1, (1, 1), pair, x, y, (i, mid), True)

        u = len(bm)
        need(u == (outer[1] == 0) + (outer[3] == 0), "provisional width")
        # Preserve the common CD format using two copies of a two-bit output.
        # Low u bits use the nested square, high 2-u bits go through M.
        xx, yy = [], []
        for _ in range(2):
            a, b = field(), field()
            path("M", a, b, 1 << (2 - u))
            for role, out, spare in (("C", xx, a), ("D", yy, b)):
                ext = field()
                boundary[role].append(ext)
                if u:
                    active = field()
                    out.append(active)
                    add(role, (ext, active, spare), ((v, v % (1 << u), v >> u) for v in range(4)))
                else:
                    path(role, ext, spare, 4)

        if u:
            ni, mi = field(), field()
            # Concatenate provisional labels by local maps at B, N and M.
            b_legs, m_legs = zip(*bm)
            via = field()
            words = [(z,) + tuple((z >> t) & 1 for t in range(u)) for z in range(1 << u)]
            add("B", (via,) + b_legs, words)
            path("N", via, ni, 1 << u)
            add("M", (mi,) + m_legs, words)
            levels = (1, 1) if u == 1 else ((2, 3) if flips else (2, 1))
            square("C", "D", "N", "M", u, levels, inner, xx, yy, (ni, mi))
        else:
            need(inner == (), "one branch at width zero")
            # N has the unit array before common-selector checks.
            add("N", (), [()])

        # No unintended B--M communication, including all order choices.
        allowed = {"AC", "BC", "AM", "BN", "CM", "CN", "DM", "DN"}
        incident = defaultdict(list)
        for site, ar in nodes.items():
            for names, _ in ar:
                for key in names:
                    incident[key].append(site)
        ends = tuple(v for role in "ABCD" for v in boundary[role])
        for key, roles in incident.items():
            if key in ends:
                need(len(roles) == 1 and key in boundary[roles[0]], "correct boundary site")
            else:
                need(len(roles) == 2, "binary internal incidence")
                need(roles[0] == roles[1] or "".join(sorted(roles)) in allowed, "legal supply")
        need(set(incident).issuperset(ends), "no lost outputs")
        return nodes, ends, u


    def evaluate(nodes, ends, layout):
        """First merge all factors at each occupied host, then contract hosts."""
        hosts = defaultdict(list)
        for site, dest in zip("ABCDMN", layout):
            hosts[dest].extend(nodes[site])
        names, entries = contract([contract(arrays) for arrays in hosts.values()])
        need(set(names) == set(ends), "exterior legs after grouping")
        positions = [names.index(x) for x in ends]
        return {tuple(row[i] for i in positions) for row in entries}


    def run():
        # Include the four possible inner terms only when the bundle is nonempty.
        # The second run varies a level subspace. Both results must be identical.
        comparisons = 0
        branches = 0
        for flips in (False, True):
            contributions = Counter()
            bundles = Counter()
            for outer in product((0, 1), repeat=4):
                active = outer[1] == 0 or outer[3] == 0
                for inner in product((0, 1), repeat=2 if active else 0):
                    nodes, ends, width = branch(outer, inner, flips)
                    vals = evaluate(nodes, ends, "ABCDMN")
                    for layout in ("ABADAD", "ABBDDB"):
                        need(vals == evaluate(nodes, ends, layout), "layout invariant")
                    contributions.update(vals)
                    bundles[width] += 1
                    branches += 1
            need(bundles == {0: 4, 1: 32, 2: 16}, "outer-conditioned inner selectors")
            need(max(contributions.values()) >= 3, "nontrivial cancellations")
            support = {row for row, n in contributions.items() if n % 2}
            pairs = list(product(range(2), repeat=4))
            extended = list(product(range(2), range(2), range(4), range(4)))
            target = {a + a + c + c for a in pairs for c in extended}
            need(support == target and len(support) == 1024, "nested identity on all boundaries")
            comparisons += len(pairs) ** 2 * len(extended) ** 2
        print("Nested CAR | %d branches in three placements, %d full boundary coefficients"
              % (branches, comparisons))

    run()


def verify_tag():
    """Exact tagged-permutation arithmetic, pins, length lift and savings ledger.

    The h=1 test is exhaustive over tags and both lists and all reserve choices.
    For h=2 it covers every tag tuple, all payloads on valid tags via a bit-vector
    product test, and all comparison-word choices on selected boundary arrays.
    """

    from itertools import product, permutations
    from fractions import Fraction as F
    from math import comb


    def require(condition, label):
        if not condition:
            raise ArithmeticError("tag verification failed: " + label)


    def fields(h, *pieces):
        """Concatenate literal (width, value) pairs and check the total word size."""
        n, x = 0, 0
        for size, value in pieces:
            require(0 <= value < 1 << size, "field range")
            n += size
            x = (x << size) | value
        require(n == 2 * (h + 1), "word width")
        return x


    def run():
        tags_checked = sums = choices = fast = translated = 0
        for h in (1, 2):
            n = 1 << h
            letters = tuple(range(n))
            strings = tuple(product(letters, repeat=n))
            address = [fields(h, (1, 0), (h, i), (h+1, 0)) for i in letters]
            filler = [fields(h, (1, 1), (h, i), (h+1, 0)) for i in letters]
            reserve = [fields(h, (h, i), (1, 1), (h, 0), (1, 0)) for i in letters]
            compare = [[fields(h, (h, i), (1, 0), (h, x), (1, 0)) for x in letters]
                       for i in letters]
            allwords = reserve + [w for row in compare for w in row]
            require(len(set(allwords)) == len(allwords), "comparison alphabet injective")
            valid = set(permutations(letters))
            for tag in strings:
                first = [address[j] for j in tag] + filler
                indicator = int(len(set(first)) == 2 * n)
                require(indicator == int(tag in valid), "tag pass")
                tags_checked += 1
                # Test the actual distinctness arrays with no algebraic shortcuts.
                for x in (strings if h == 1 else strings[::85] + (letters,)):
                    xw = tuple(compare[j][b] for j, b in zip(tag, x))
                    for y in (strings if h == 1 else strings[::85] + (letters[::-1],)):
                        count = 0
                        for mask in range(1 << n):
                            yw = tuple(compare[i][y[i]] if (mask >> i) & 1 else reserve[i]
                                       for i in letters)
                            count += (len(set(xw + yw)) == 2 * n)
                            choices += 1
                        desired = indicator * int(all(y[tag[i]] == x[i] for i in letters))
                        require(indicator * (count % 2) == desired, "signed sum modulo two")
                        if indicator:
                            mismatch = sum(y[tag[i]] != x[i] for i in letters)
                            require(count == 1 << mismatch, "independent choices")
                        sums += 1
                if not indicator:
                    continue
                # Bit j of equality[i][x] checks address i in the j-th output list.
                # XOR with the constant reserve indicator implements the binary sum.
                unit = (1 << len(strings)) - 1
                equality = [[sum(1 << pos for pos, ys in enumerate(strings) if ys[i] == x)
                             for x in letters] for i in letters]
                for x in strings:
                    conjunction = unit
                    output = [None] * n
                    for i, j in enumerate(tag):
                        bad = unit ^ equality[j][x[i]]
                        conjunction &= unit ^ bad
                        output[j] = x[i]
                    position = 0
                    for digit in output:
                        position = n * position + digit
                    require(conjunction == 1 << position, "all output lists")
                    fast += len(strings)

        # The version in the proof conjugates the second network on *both* ends.
        for h in range(1, 8):
            b = 1 << (h.bit_length() - 1)
            d = b << h

            def swap(index):
                word, slot = divmod(index, b)
                return ((word & -b) + slot) * b + (word & (b - 1))

            reverse = [swap(i) for i in range(d)]
            require(all(reverse[reverse[i]] == i for i in range(d)), "coordinate swap")
            for src in range(d):
                for mask in range(d):
                    first = src ^ ((mask // b) * b)
                    second = reverse[first] ^ ((mask % b) * b)
                    target = reverse[second]
                    require(target == src ^ mask, "two layers realize full XOR")
                    translated += 1

        for w in range(1, 1025):
            small = 2 * w * (1 << w)
            large = 2 * (w+1) * (2 << w)
            require(small < large <= 4 * small, "bounded length gaps")
            if w >= 2:
                h = w - 1
                require(small == 4 * (1 << h) * (h+1), "distinctness length")
                b = 1 << (h.bit_length() - 1)
                require(b <= h < 2 * b, "payload pins keep at least half")
        # §7. Verify the degree-(R+1) binomial comparison, including
        # threshold checks where the final 2^M itself would be huge.
        counts = 0
        for r in tuple(range(1, 13)) + (31,99, 10**256-1):
            k = r + 1
            for inv in (1,2,17,513,1<<80):
                for c in (1,3,10**256-1):
                    base = 2*inv*k
                    # At y >= c * base^k use M=floor(y/inv). For astronomical
                    # k check the monomial powers symbolically on each side.
                    left = (k, 0, k)
                    right = (r, 1, k)
                    after = (right[0]+1, right[1]-1, right[2])
                    require(left==after and k>=2 and base>=2*inv and c>=1, "threshold degrees")
                    for m in (k, k+1, base, base*c+17):
                        for i in (0,1,k//2,k-1):
                            require((m-i)*k-(k-i)*m==i*(m-k)>=0,"factor bound")
                            counts+=1
                    if k<=100:
                        y = c*base**k
                        m=y//inv
                        require(m>=k and 2*m*inv>=y and y>=2*inv*k, "floor at threshold")
                        if inv<=17 and c<=3 and k<=32:
                            require(comb(m,k)>=c*y**r,"binomial lower term")
                        if m<=10000:
                            require((1<<m)>=comb(m,k),"subset count")
        print(f"Exact eventual comparison | {counts} factor checks, including C=R=10^256-1")
        for j in range(1, 257):
            require(F(1, 2*j) + F(1, 2*j) == F(1, j), "unit versus big-O exponents")

        print(f"Tag | {tags_checked} tag tuples, {choices} reserve assignments, "
              f"{sums} signed sums, {fast} packed payload comparisons, "
              f"{translated} conjugated translations")

    run()


def verify_flow():
    """Exact finite checks for the degree refresh, using only Python 3.9+.

    The entropy certificate is an integer inequality independent of graph order.
    Small instances exercise the two-tag address maps, cut expansion, coarea,
    Laplacian flows down to individual edge paths, proportional splitting with a
    single common denominator, rounding, padding and stacking with lane shifts.
    The uniform-channel graphs below are small XOR switch examples. Their size
    bound is used only at the tested orders. The hypothesized cheap tagged circuit
    at a large frozen order is an input to the mathematical implication.
    """

    from fractions import Fraction as Q
    from itertools import combinations, product
    from math import comb, isqrt, lcm


    def need(condition, message):
        # The checks must survive python -O.
        if not condition:
            raise ArithmeticError("refresh check failed: " + message)


    def norm2(values):
        return sum(x * x for x in values)


    def translations():
        """Swap the low word-address bits with the bit index between tag layers."""
        count = 0
        for h in range(1, 9):
            words = 1 << h
            b = 1 << (h.bit_length() - 1)
            d = words * b
            hit = [bytearray(d) for _ in range(d)]
            for a, v in product(range(b), range(words)):
                image = bytearray(d)
                for i in range(words):
                    first = i ^ a
                    high, bit = first & -b, first & (b - 1)
                    for j in range(b):
                        x = i * b + j
                        word = (high + j) ^ v
                        y = word * b + bit
                        if image[y] or hit[x][y]:
                            raise ArithmeticError("repeated permutation image or ordered pair")
                        image[y] = hit[x][y] = 1
                need(all(image), "missing permutation image")
            need(all(all(row) for row in hit), "missing source-destination pair")
            count += d * d
        return count


    def entropy_certificate():
        # At D/s=2 use e<3 (1/j! <= 2^(1-j) for j>=1, strict for j>=3).
        # 2^(20 H_2(1/20)) = 20^20 / 19^19. Raise the base bound to 20.
        need(6**20 * 20**320 * 2**160 < 19**304 * 2**304,
             "entropy union bound must be strictly below 2^(-8s)")
        need(19 * 16 > 20 and Q(1, 2**8 - 1) < 1,
             "decrease with D/s and geometric series")
        for m in range(16, 513, 16):
            tail = sum(comb(m, i) for i in range(m // 20 + 1))
            need(tail**20 * 19**(19 * m) <= 20**(20 * m), "entropy tail")
        # The retained indicators share permutations. Within one permutation,
        # sampling without replacement costs at most (s/D)^r for r fixed slots.
        for d in range(2, 65):
            for s in range(1, d // 2 + 1):
                num = den = 1
                for r in range(1, s + 1):
                    num *= s + 1 - r
                    den *= d + 1 - r
                    need(num * d**r <= den * s**r, "sampling without replacement")


    C = Q(16, 20)
    DELTA = 32
    K = 100
    # The explicit small-order XOR switches use at most A D edges of degree 2A.
    A = 4
    K0 = 2 * (K + A)
    K1 = 8 * K0
    # Two demand matrices, each with two balancing and two uniform graphs.
    MAX_INTERNAL = 2 * (2 * DELTA + 2 * (2 * A))
    D0 = 1 << (2 * MAX_INTERNAL).bit_length()
    CSTAR = D0 * (1 + 2 * K1)


    def graph(d):
        """Fixed examples of 16 permutations. Loops are removed, repeats retained."""
        state = 140159 + d
        edges = []
        out = [[] for _ in range(d)]
        for _ in range(16):
            perm = list(range(d))
            for i in range(d - 1, 0, -1):
                state = (1664525 * state + 1013904223) % (1 << 32)
                j = (state >> 12) % (i + 1)
                perm[j], perm[i] = perm[i], perm[j]
            need(sorted(perm) == list(range(d)), "bad permutation")
            for u, v in enumerate(perm):
                if u != v:
                    out[u].append(v)
                    edges.append((u, v))
        deg = degrees(d, edges)
        need(max(deg) <= DELTA and all(2 * len(out[i]) == deg[i] for i in range(d)),
             "balanced directed degrees")
        cuts = 0
        for s in range(1, d // 2 + 1):
            for part in combinations(range(d), s):
                group = set(part)
                leaving = sum(v not in group for u in part for v in out[u])
                need(5 * leaving >= 4 * s, "expansion before erasing orientations")
                cuts += 1
        return edges, cuts


    def degrees(d, edges):
        result = [0] * d
        for u, v in edges:
            need(0 <= u < d and 0 <= v < d and u != v, "loop or invalid endpoint")
            result[u] += 1
            result[v] += 1
        return result


    def pad(deg, d0):
        """Test actual half-list pairing and both directed degree constraints."""
        target = d0 - 1
        need(target >= 2 * max(deg) and d0 >= 4 and d0 & (d0 - 1) == 0,
             "insufficient internal target")
        gaps = [target - a for a in deg]
        length = sum(gaps)
        need(length % 2 == 0 and 2 * max(gaps) <= length, "unpairable stubs")
        stubs = [v for v, gap in enumerate(gaps) for _ in range(gap)]
        mid = length // 2
        add = degrees(len(deg), zip(stubs[:mid], stubs[mid:]))
        # Every padded edge is made bidirectional. One external arc each way.
        need(all(old + extra + 1 == d0 for old, extra in zip(deg, add)),
             "unequal padded in/out degree")
        return mid


    def exhaustive_padding():
        count = 0
        for d, max_mult in [(2, 7), (4, 2), (6, 1)]:
            pairs = list(combinations(range(d), 2))
            for multiplicities in product(range(max_mult + 1), repeat=len(pairs)):
                deg = [0] * d
                for (u, v), mult in zip(pairs, multiplicities):
                    deg[u] += mult
                    deg[v] += mult
                pad(deg, 16)
                count += 1
        return count


    def adjugate(d, edges):
        """Exact elimination for L+11^T and an integer certificate of the inverse."""
        mat = [[1] * d for _ in range(d)]
        for u, v in edges:
            mat[u][u] += 1
            mat[v][v] += 1
            mat[u][v] -= 1
            mat[v][u] -= 1
        rows = [[Q(x) for x in row] + [Q(i == j) for j in range(d)]
                for i, row in enumerate(mat)]
        det = Q(1)
        for i in range(d):
            # Positive definiteness ensures the pivots are positive in this order.
            a = rows[i][i]
            need(a > 0, "singular Laplacian on the mean-zero subspace")
            det *= a
            rows[i] = [v / a for v in rows[i]]
            for j in range(d):
                if j != i:
                    z = rows[j][i]
                    rows[j] = [x - z * y for x, y in zip(rows[j], rows[i])]
        need(det.denominator == 1, "nonintegral determinant")
        adj = [[int(det * x) for x in row[d:]] for row in rows]
        for i, j in product(range(d), repeat=2):
            v = sum(mat[i][k] * adj[k][j] for k in range(d))
            need(v == det * (i == j), "adjugate certificate")
        return det.numerator, adj


    def poincare(z, edges):
        d = len(z)
        med = sorted(z)[(d - 1) // 2]
        both = 0
        for sign in [1, -1]:
            g = [max(0, sign * (x - med)) for x in z]
            sq = [x * x for x in g]
            mass = sum(sq)
            area = perimeter = last = 0
            for level in sorted(set(sq) - {0}):
                active = [a >= level for a in sq]
                boundary = sum(active[u] != active[v] for u, v in edges)
                need(2 * sum(active) <= d and boundary >= C * sum(active),
                     "superlevel cut")
                area += (level - last) * sum(active)
                perimeter += (level - last) * boundary
                last = level
            variation = sum(abs(sq[u] - sq[v]) for u, v in edges)
            energy = sum((g[u] - g[v])**2 for u, v in edges)
            plus = sum((g[u] + g[v])**2 for u, v in edges)
            need(area == mass and perimeter == variation >= C * mass, "coarea")
            need(variation**2 <= energy * plus <= energy * 2 * DELTA * mass,
                 "coarea Cauchy-Schwarz")
            need(mass <= K * energy, "one-sided Poincare")
            both += energy
        full = sum((z[u] - z[v])**2 for u, v in edges)
        need(both <= full, "median split increases energy")
        need(d * norm2(z) - sum(z)**2 <= d * norm2(x - med for x in z)
             <= d * K * both, "mean-zero Poincare")
        return full


    def round_flow(edges, z, cap, sink, scale):
        """Optional integral version. Round inside floor/ceil while preserving balance."""
        d = len(z)
        arcs = [(u, v) if z[u] >= z[v] else (v, u) for u, v in edges]
        arcs += [(i, d) for i in range(d)]
        original = cap + sink
        val = original[:]
        price = [2 * (f // scale) + 1 for f in cap] + [0] * d
        for step in range(len(arcs) + 1):
            adj = [[] for _ in range(d + 1)]
            for i, (u, v) in enumerate(arcs):
                if val[i] % scale:
                    adj[u].append((i, 1, v))
                    adj[v].append((i, -1, u))
            if not any(adj):
                break
            need(all(len(row) != 1 for row in adj), "fractional leaf")
            u = next(i for i, row in enumerate(adj) if row)
            seen, walk, last = {}, [], -1
            while u not in seen:
                seen[u] = len(walk)
                i, sign, u = next(entry for entry in adj[u] if entry[0] != last)
                walk.append((i, sign))
                last = i
            cycle = walk[seen[u]:]
            if sum(sign * price[i] for i, sign in cycle) > 0:
                cycle = [(i, -sign) for i, sign in cycle]
            amount = min((-sign * val[i]) % scale for i, sign in cycle)
            need(amount > 0, "zero cycle augmentation")
            for i, sign in cycle:
                val[i] += sign * amount
        else:
            raise ArithmeticError("flow rounding failed to terminate")
        need(all(x % scale == 0 and abs(x - y) < scale for x, y in zip(val, original)),
             "integral capacity bounds")
        need(sum(c * (x - y) for c, x, y in zip(price, val, original)) <= 0,
             "cost of flow rounding")
        div = [0] * (d + 1)
        for (u, v), x, y in zip(arcs, val, original):
            div[u] += x - y
            div[v] -= x - y
        need(not any(div), "integer divergence changed")
        rem = [f % scale for f in cap]
        secant = norm2(cap) + sum(r * (scale - r) for r in rem)
        need(norm2(val[:-d]) <= secant <= norm2(cap) + 4 * d * scale**2,
             "rounding energy")
        return [x // scale for x in val[:-d]], [x // scale for x in val[-d:]]


    def balance(a, edges, det, adj, integral=False):
        """Load a_i/d. Path units are 1/F, or 1 for the integral variant."""
        d = len(a)
        total = sum(a)
        scale = det * d * d
        src = [v * det * d for v in a]
        sink = [total * det] * d
        z = [sum(t * (d * v - total) for t, v in zip(row, a)) for row in adj]
        need(sum(z) == 0, "potential gauge")
        downhill = [[] for _ in range(d)]
        cap = []
        div = [0] * d
        for number, (u, v) in enumerate(edges):
            if z[u] < z[v]:
                u, v = v, u
            load = z[u] - z[v]
            if load > 0:
                downhill[u].append((number, v))
            cap.append(load)
            div[u] += load
            div[v] -= load
        need(div == [x - y for x, y in zip(src, sink)], "gradient divergence")
        work = norm2(cap)
        need(work == poincare(z, edges) == sum(x * y for x, y in zip(z, src)),
             "z^T L z = z^T a")
        need(work**2 <= norm2(z) * norm2(src) and work <= K * norm2(src),
             "gradient energy")
        if integral:
            need(all(x % scale == 0 for x in src), "nonintegral input")
            cap, sink = round_flow(edges, z, cap, sink, scale)
            src = [x // scale for x in src]
            work = norm2(cap)
            scale = 1
            need(work <= K * norm2(src) + 4 * d, "rounded balancing energy")

        # Subtract paths through the acyclic graph with a supersource/supersink.
        avail, due, left = src[:], sink[:], cap[:]
        paths = [[] for _ in range(d)]
        for i in range(d):
            while avail[i]:
                v = i
                amount = avail[i]
                route = []
                while not due[v]:
                    for number, dest in downhill[v]:
                        if left[number]:
                            need(z[v] > z[dest] and len(route) < d - 1, "acyclicity")
                            route.append(number)
                            amount = min(amount, left[number])
                            v = dest
                            break
                    else:
                        raise ArithmeticError("stuck during path subtraction")
                amount = min(amount, due[v])
                need(amount > 0, "empty path piece")
                for number in route:
                    left[number] -= amount
                avail[i] -= amount
                due[v] -= amount
                paths[i].append((v, tuple(route), amount))
        need(not any(avail + due + left), "uncleared path residual")
        # Reconstruct every labelled edge from its path occurrences.
        restored = [0] * len(edges)
        received = [0] * d
        for i, row in enumerate(paths):
            need(sum(amount for _, _, amount in row) == src[i], "source marginal")
            for dest, route, amount in row:
                v = i
                for number in route:
                    u, w = edges[number]
                    need(v in (u, w), "broken path")
                    restored[number] += amount
                    v = u + w - v
                need(v == dest, "path endpoint")
                received[dest] += amount
        need(received == sink and restored == cap, "path marginals")
        need(sum(src) * d == total * scale, "path scale")
        return paths, work


    def switches(d):
        """Small common topology for XOR permutations, one wire per ordered pair."""
        bits = d.bit_length() - 1
        need(1 << bits == d and bits <= A, "example topology size")
        channels = [(i, i ^ (1 << k)) for k in range(bits) for i in range(d)]
        seen = set()
        for mask in range(d):
            states = list(range(d))
            used = set()
            for k in range(bits):
                if mask & (1 << k):
                    for i, x in enumerate(states):
                        number = k * d + x
                        need(number not in used and channels[number][0] == x,
                             "conflict on uniform switch")
                        used.add(number)
                        states[i] = channels[number][1]
                need(sorted(states) == list(range(d)), "switch layer is not a permutation")
            for i, v in enumerate(states):
                need(v == i ^ mask, "incorrect switch routing")
                seen.add((i, v))
        need(len(seen) == d**2 and len(channels) <= A * d, "incomplete uniform graph")
        return channels


    class Mixer:
        """Explicit integral scaling common to every direction on the 1/D grid."""

        def __init__(self, d):
            self.d = d
            self.edges, self.cuts = graph(d)
            self.channels = switches(d)
            self.det, self.adj = adjugate(d, self.edges)
            self.F = d * d * self.det
            self.L = lcm(*range(1, d * d + 1))
            self.M = (self.F * self.L)**2
            self.padding = pad(degrees(d, self.edges * 4 + self.channels * 4), D0)
            self.matrices = self.pieces = self.paths = 0

        def template(self, k):
            """Demand k_ij/d. Return the energy of M copies before mass division."""
            d, F, M = self.d, self.F, self.M
            need(len(k) == d and all(len(row) == d for row in k)
                 and all(0 <= a <= d for row in k for a in row), "direction grid")
            rows = list(map(sum, k))
            cols = list(map(sum, zip(*k)))
            total = sum(rows)
            e = sum(map(norm2, k))
            need(max(norm2(rows), norm2(cols)) <= d * e and total**2 <= d * d * e,
                 "marginal and total squared loads")
            x, ex = balance(rows, self.edges, self.det, self.adj)
            y, ey = balance(cols, self.edges, self.det, self.adj)
            self.paths += sum(map(len, x + y))
            used_x = [[0] * len(paths) for paths in x]
            used_y = [[0] * len(paths) for paths in y]
            # Every intermediate gets the same amount from a path pair.
            # Accumulate one copy and duplicate only after checking each pair.
            via = [[0] * d for _ in range(d)]
            for i, j in product(range(d), repeat=2):
                if k[i][j] == 0:
                    continue
                rc = rows[i] * cols[j]
                need(rc > 0 and self.L**2 % rc == 0, "common path denominator")
                # Per intermediate vertex: k_ij X Y / (R_i C_j F^2).
                factor = k[i][j] * (self.L**2 // rc)
                restored = 0
                for px, (u, _, X) in enumerate(x[i]):
                    for py, (v, _, Y) in enumerate(y[j]):
                        units = factor * X * Y
                        need(units * rc * F**2 == M * k[i][j] * X * Y,
                             "nonintegral split")
                        used_x[i][px] += d * units
                        used_y[j][py] += d * units
                        restored += d * units
                        via[u][v] += units
                        self.pieces += d
                need(restored * d == M * k[i][j], "pair conservation")
            for used, paths in ((used_x, x), (used_y, y)):
                for i, row in enumerate(paths):
                    need([amount * (M // F) for _, _, amount in row] == used[i],
                         "path reproduction after coupling")
            left = [[0] * d for _ in range(d)]
            right = [[0] * d for _ in range(d)]
            for u, v, mid in product(range(d), repeat=3):
                left[u][mid] += via[u][v]
                right[mid][v] += via[u][v]
            need(all(units * d**3 == M * total for row in left + right for units in row),
                 "two uniform ordered-pair stages")
            # Every uniform edge can reserve all D masks even when a mask is idle.
            width = d * left[0][0]
            need(width * d**2 == total * M, "uniform supply width")
            energy = (ex + ey) * (M // F)**2 + 2 * len(self.channels) * width**2
            need(energy <= K0 * d * e * (M // d)**2, "fractional energy estimate")
            self.matrices += 1
            return energy

        def supply(self, w, positive_grid=False):
            """Round a vector using comparisons of integer squares only."""
            d, M = self.d, self.M
            E = sum(map(norm2, w))
            if not E:
                return 0
            k = []
            for row in w:
                result = []
                for value in row:
                    v = value**2 * d**2
                    num = (1 + isqrt((v - 1) // E)) if v else int(positive_grid)
                    need(0 <= num <= d and num**2 * E >= v
                         and ((num - 1)**2 * E < v if v else num == int(positive_grid)),
                         "round-up grid comparison")
                    result.append(num)
                k.append(result)
            need(sum(map(norm2, k)) <= 4 * d**2, "rounded norm")
            n = 1 + isqrt((E - 1) // M**2)
            need(((n - 1) * M)**2 < E <= (n * M)**2 <= 2 * (E + M**2),
                 "template repetition count")
            for i, j in product(range(d), repeat=2):
                provided = n * (M // d) * k[i][j]
                need(provided >= w[i][j], "insufficient demand after pinning")
            energy = self.template(k) * n**2
            need(energy <= K1 * d * (E + M**2), "integer supply energy")
            return energy


    def perfect_matching(weights):
        """Find a perfect matching in the positive support of a regular matrix."""
        d = len(weights)
        owner = [-1] * d

        def match(u, visited):
            for v, value in enumerate(weights[u]):
                if value and v not in visited:
                    visited.add(v)
                    if owner[v] == -1 or match(owner[v], visited):
                        owner[v] = u
                        return True
            return False

        for u in range(d):
            need(match(u, set()), "no augmenting path")
        need(sorted(owner) == list(range(d)), "incomplete matching")
        return [(u, v) for v, u in enumerate(owner)]


    def integral_template(mixer, w):
        """Optional reset by integer balancing and weighted edge coloring."""
        d = mixer.d
        rows = list(map(sum, w))
        cols = list(map(sum, zip(*w)))
        total = sum(rows)
        energy = sum(map(norm2, w))
        r = (total + d - 1) // d
        limit = (r + d - 1) // d
        need(limit == (total + d**2 - 1) // d**2, "per-pair capacity")

        def transport(sums):
            paths, work = balance([d * x for x in sums], mixer.edges,
                                  mixer.det, mixer.adj, integral=True)
            # Retain one mutable chunk per path, indexed by source endpoint.
            return [[[v, n] for v, _, n in row] for row in paths], work

        x, ex = transport(rows)
        y, ey = transport(cols)
        real = [[0] * d for _ in range(d)]
        for i, j in product(range(d), repeat=2):
            residue = w[i][j]
            while residue:
                u, a = x[i][-1]
                v, b = y[j][-1]
                n = min(a, b, residue)
                need(n > 0, "empty path intersection")
                real[u][v] += n
                residue -= n
                for stack in (x[i], y[j]):
                    stack[-1][1] -= n
                    if not stack[-1][1]:
                        stack.pop()
        need(not any(x + y) and sum(map(sum, real)) == total, "unpaired chunks")
        row_gap = [r - sum(row) for row in real]
        col_gap = [r - sum(col) for col in zip(*real)]
        need(set(row_gap + col_gap) <= {0, 1}, "rounded endpoint totals")
        reg = [row[:] for row in real]
        for u, v in product(range(d), repeat=2):
            extra = min(row_gap[u], col_gap[v])
            reg[u][v] += extra
            row_gap[u] -= extra
            col_gap[v] -= extra
        need(not any(row_gap + col_gap), "regularization residual")
        left = [[0] * d for _ in range(d)]
        right = [[0] * d for _ in range(d)]
        steps = used = 0
        while used < r:
            need(all(sum(row) == r - used for row in reg + list(zip(*reg))),
                 "lost regularity")
            matching = perfect_matching(reg)
            batch = min(reg[u][v] for u, v in matching)
            need(0 < batch <= r - used, "invalid matching multiplicity")
            for u, v in matching:
                reg[u][v] -= batch
            steps += 1
            need(steps <= d**2, "too many matching decompositions")
            while batch:
                mid = used // limit
                count = min(batch, limit - used % limit)
                for u, v in matching:
                    n = min(real[u][v], count)
                    left[u][mid] += n
                    right[mid][v] += n
                    real[u][v] -= n
                batch -= count
                used += count
        need(not any(map(sum, reg + real)), "residual after matching decomposition")
        need(sum(map(sum, left)) == sum(map(sum, right)) == total,
             "two-stage integral flow conservation")
        need(all(0 <= val <= limit for row in left + right for val in row),
             "uniform pair capacity exceeded")
        width = d * limit
        need(width**2 <= 2 * (energy + d**2), "integral uniform width")
        cost = ex + ey + 2 * len(mixer.channels) * width**2
        need(cost <= (2 * K + 4 * A) * d * energy + 8 * d + 4 * A * d**3,
             "polynomial additive estimate")
        return steps


    def tied_bundles():
        """Enumerate GF(2) entries of translated external wire equalities."""
        checked = 0
        for d, cap in ((2, 2), (4, 1)):
            for sizes in product(range(cap + 1), repeat=d):
                labels = list(product(*(range(1 << b) for b in sizes)))
                for shift in range(d):
                    segment_order = [j ^ shift for j in range(d)]
                    dest_labels = list(product(*(range(1 << sizes[j]) for j in segment_order)))
                    for src, dst in product(labels, dest_labels):
                        v = 0
                        for external in labels:
                            source_ties = src == external
                            target_ties = all(dst[j] == external[segment_order[j]]
                                              for j in range(d))
                            v ^= int(source_ties and target_ties)
                        need(v == all(src[j] == dst[j ^ shift] for j in range(d)),
                             "external GF(2) wire identity")
                        checked += 1
        return checked


    def stacking(mixer, multiplier):
        """A whole degree reset on three bases, two residual lanes, D stack lanes."""
        d = mixer.d
        P = 6 * d
        p = Q(1, P * d)
        new_p = Q(1, P * D0)
        need(d * p / new_p == D0, "degree cancellation")
        blocks = list(product(range(3), range(2)))
        # Half-wire matrices indexed by old position in the stack and slot.
        out, inc = [{block: [[0] * d for _ in range(d)] for block in blocks}
                    for _ in range(2)]
        old_sq = external_sq = self_sq = 0
        endpoints, bundles = set(), set()
        for x, g, s in product(range(3), range(2), range(d)):
            y = (x + 1 + s % 2) % 3
            t = s ^ 1
            g2 = g ^ ((x + s) & 1)
            shift = (3 * s + x) % d
            need((y, g2, t) not in bundles and x != y, "external arcs")
            bundles.add((y, g2, t))
            width = 0
            for j in range(d):
                j2 = j ^ shift
                endpoints.add((y, g2, t, j2))
                w = multiplier * ((x * 7 + s * 11 + j * 19 + g * 3) % 23)
                old_sq += w**2
                width += w
                if j != s:
                    out[x, g][j][s] = w
                else:
                    self_sq += w**2
                if j2 != t:
                    inc[y, g2][j2][t] = w
                else:
                    self_sq += w**2
            external_sq += width**2
        need(len(bundles) == P and len(endpoints) == P * d, "bijection of external slots")
        old = old_sq / p
        need(external_sq / new_p <= D0 * old, "external energy")
        ties = supply = 0
        for mats in (out, inc):
            for block in blocks:
                w = mats[block]
                ties += sum(map(norm2, w))
                supply += mixer.supply(w)
        need(ties + self_sq == 2 * p * old, "incoming and outgoing tie energies")
        need(supply <= K1 * d * ties + 2 * P * K1 * mixer.M**2, "internal energy")
        additive = 2 * P**2 * D0 * K1 * mixer.M**2
        new = (external_sq + supply) / new_p
        need(new <= CSTAR * old + additive, "complete normalized refresh")


    def run():
        ordered = translations()
        entropy_certificate()
        need(2 * DELTA / C**2 == K, "uniform Poincare constant")
        examples = exhaustive_padding()
        entries = tied_bundles()
        print(f"Refresh | {ordered:,} ordered pairs, 16-permutation entropy bound < 2^(-8s), "
              f"{examples:,} padding graphs, {entries:,} GF(2) entries")
        matrices = paths = pieces = cuts = vectors = resets = 0
        integer_cases = matchings = 0
        for d in (2, 4, 8, 16):
            mixer = Mixer(d)
            cuts += mixer.cuts
            if d <= 8:
                lim = 2 if d <= 4 else 1
                for z in product(range(-lim, lim + 1), repeat=d):
                    poincare(z, mixer.edges)
                    vectors += 1
            if d == 2:
                for a, b, c, e in product(range(3), repeat=4):
                    mixer.template([[a, b], [c, e]])
                    matchings += integral_template(mixer, [[a, b], [c, e]])
                    integer_cases += 1
            # Include zero, sparse, equal, highly unequal, exact grid and
            # one-sided sqrt rounding cases, with and without positive padding.
            M = mixer.M
            for value in (0, 1, M - 1, M, M + 1, M**2 + 1):
                w = [[0] * d for _ in range(d)]
                w[0][-1] = value
                mixer.supply(w)
                mixer.supply(w, positive_grid=True)
            mixer.supply([[1] * d for _ in range(d)])
            mixer.supply([[M * (i == j) + 1 for i in range(d)] for j in range(d)])
            for value in (0, 1, d - 1, d, d + 1, d**2 + 1, M + 1):
                for w in (
                    [[value * (i == 0 and j == d - 1) for j in range(d)] for i in range(d)],
                    [[value + (3 * i + 5 * j + i * j) % 11 for j in range(d)] for i in range(d)],
                    [[value * (i == j) + (i < j) for j in range(d)] for i in range(d)],
                ):
                    matchings += integral_template(mixer, w)
                    integer_cases += 1
            for multiplier in (0, 1, M + 1):
                stacking(mixer, multiplier)
                resets += 1
            matrices += mixer.matrices
            paths += mixer.paths
            pieces += mixer.pieces
        print(f"Refresh | {cuts:,} cuts, {vectors:,} coarea vectors, {matrices:,} integral "
              f"templates, {paths:,} paths, {pieces:,} split pieces by multiplicity, "
              f"{resets} full resets")
        print(f"Integral refresh variant | {integer_cases} matrices, "
              f"{matchings:,} weighted perfect matchings")

    run()


def verify_packing():
    """Exact finite tests of the quadratic packing and one entire shrink.

    The small multigraph uses every tag and both remaining lanes. Slots are
    represented by consecutive runs, including runs that carry zero bits. The
    tournament test also uses all 2d+1 colors. The numerical shrink uses a real
    path identity only on deliberately AB-heavy examples. Its rational masses
    and margin are examples, not certificates for all demand directions.
    """

    from collections import Counter
    from fractions import Fraction as F
    from functools import lru_cache
    from itertools import combinations


    def _check(ok, label):
        if not ok:
            raise AssertionError("packing: " + label)


    def _ceiling_power(x):
        n = (x.numerator + x.denominator - 1) // x.denominator
        return 1 << (n - 1).bit_length()


    def _split(width, slots):
        a, r = divmod(width, slots)
        return [a + 1] * r + [a] * (slots - r)


    def _split_square(width, slots):
        pieces = _split(width, slots)
        q = sum(z*z for z in pieces)
        r = width % slots
        _check(sum(pieces) == width and min(pieces) >= 0, "integral subdivision")
        _check(slots*q - width*width == r*(slots-r) <= slots*slots//4,
               "variance remainder")
        return q


    # G1 is local in layout 1. G2 is local in layout 2.
    _GROUPS = (("AC", "AM", "CM", "DN"), ("BC", "BN", "CN", "DM"))
    _R = F(1, 3)
    _KAPPA, _THETA = F(3, 4), F(1, 5)
    _MASS = (_R + _THETA*(_KAPPA-1), _THETA, F(1, 2) - _THETA*_KAPPA, F(1, 2))
    _DELTA, _MARGIN = F(1, 16), F(7, 4)
    _RHO = _MARGIN / (2*(1-_DELTA))
    _SCALE = _ceiling_power(1 / (min(_MASS)*_DELTA))  # d'/(dK)
    _MULT = tuple(int(_SCALE*q) for q in _MASS)


    @lru_cache(maxsize=None)
    def _routed(a, b):
        """AB splits between ACB and AMCNB. CD splits between CMD and CND."""
        short = (7*a)//10
        long = a - short
        m, n = b//2, b-b//2
        fields = ((short, long, long+m, n), (short, long, long+n, m))
        costs = tuple(sum(w*w/q for w, q in zip(group, _MASS)) for group in fields)
        _check(sum(costs) <= _MARGIN*(3*a*a+b*b), "path example motif energy")
        parts = tuple(sum(_split_square(w, s) for w, s in zip(group, _MULT))
                      for group in fields)
        for cost, squares in zip(costs, parts):
            _check(_SCALE*squares <= cost/(1-_DELTA)+F(_SCALE*sum(_MULT), 4),
                   "subdivision energy")
        return costs[0], costs[1], parts[0], parts[1], sum(fields[0]), sum(fields[1])


    def _parameters():
        _check(_MASS == (F(17, 60), F(1, 5), F(7, 20), F(1, 2)) and
               sum(_MASS) == 1+_R and _RHO == F(14, 15), "exact example constants")
        _check(all((1-_DELTA)*q <= F(m, _SCALE) <= q and m > 0
                   for m, q in zip(_MULT, _MASS)), "slot masses")
        for q in range(1, 129):
            for r in range(q):
                _split_square(q*(q+1)+r, q)
        # Exhaustive check of the special demand range used in _full.
        for a in range(80, 121):
            for b in range(16):
                _routed(a, b)


    def _trace(a, b, layout, flip):
        """Each component of the equality network must join exactly one target pair.

        Check both endpoints of every slot, including the hidden wires. An
        isolated cycle would sum to 0 over F2 and would invalidate the identity.
        """
        short = 7*a//10
        long = a-short
        m = (b+flip)//2
        n = b-m
        widths = ((short, long, long+m, n), (short, long, long+n, m))
        sites = dict(A=0, B=1, C=layout, D=2, M=(0, 2)[layout], N=(2, 1)[layout])
        edges = {}

        def connect(p, q, local=True):
            _check(p != q and (sites[p[1]] == sites[q[1]]) == local, "wire locality")
            edges.setdefault(p, []).append(q)
            edges.setdefault(q, []).append(p)

        for side in (0, 1):
            for code, width, slots in zip(_GROUPS[side], widths[side], _MULT):
                start = 0
                for length in _split(width, slots if side != layout else 1):
                    for i in range(start, start+length):
                        connect((code, code[0], i), (code, code[1], i), side == layout)
                    start += length
                _check(start == width, "slot coverage in trace")
        for i in range(short):
            connect(("AB", "A", i), ("AC", "A", i))
            connect(("AB", "B", i), ("BC", "B", i))
            connect(("AC", "C", i), ("BC", "C", i))
        for i in range(long):
            connect(("AB", "A", i+short), ("AM", "A", i))
            connect(("AB", "B", i+short), ("BN", "B", i))
            connect(("AM", "M", i), ("CM", "M", i))
            connect(("BN", "N", i), ("CN", "N", i))
            connect(("CM", "C", i), ("CN", "C", i))
        for i in range(b):
            h, j = ("M", i) if i < m else ("N", i-m)
            connect(("CD", "C", i), ("C"+h, "C", long+j))
            connect(("C"+h, h, long+j), ("D"+h, h, j))
            connect(("D"+h, "D", j), ("CD", "D", i))
        visited = set()
        for code, width in (("AB", a), ("CD", b)):
            for i in range(width):
                prev = None
                v = (code, code[0], i)
                while True:
                    _check(v not in visited, "no repeated index")
                    visited.add(v)
                    ends = [w for w in edges[v] if w != prev]
                    if not ends:
                        _check(v == (code, code[1], i), "correct opposite terminal")
                        break
                    _check(len(ends) == 1, "unambiguous propagation")
                    prev, v = v, ends[0]
        _check(len(visited) == len(edges), "no free internal cycle")


    def _graph(d, size, lanes):
        """Return arc lists, greedy linear masks, and greedy tag offsets."""
        k = (2*d+1).bit_length()
        K = d << k
        Q = 3*K//4
        bound = 2*d*((d+1)+(d+1)**2)
        J = 1 << bound.bit_length()
        _check(K == 4*d*d and Q*_R == K//4 and J//2 <= bound < J, "K,Q,J")
        out = [[] for _ in range(size)]
        inc = [[] for _ in out]
        near = [[] for _ in out]
        for x in range(size):
            for s in range(d):
                y = (x + 1 + s % (size-1)) % size
                # Independent XOR displacements on U, slot, tag and spare lane.
                edge = (y, (x*x+9*s+3) % (1 << k), (x+s+1) % d,
                        (47*x + 71*s + 13*x*s) % J, (3*x + s) % lanes)
                _check(x != y, "old loop")
                out[x].append(edge)
                inc[y].append((x, s))
                near[x].append((y, edge[3]))
                near[y].append((x, edge[3]))
        colors = []
        for x, adj in enumerate(near):
            _check(len(adj) == 2*d and len(inc[x]) == d, "regular old graph")
            used = {colors[y] for y, _ in adj if y < x}
            colors.append(next(c for c in range(1, 2*d+2) if c not in used))
        if size == 2*d+1:
            _check(len(set(colors)) == size, "tournament uses all colors")
        thick = [[bin(c & u).count("1") % 2 for u in range(1 << k)] for c in colors]
        masks = [{0} | {e[3] for e in row} for row in out]
        phi = []
        for x, adj in enumerate(near):
            blocked = {tag ^ a for _, tag in adj for a in masks[x]}
            blocked |= {tag ^ phi[y] ^ a ^ b for y, tag in adj if y < x
                        for a in masks[x] for b in masks[y]}
            _check(len(blocked) <= bound, "greedy offset capacity")
            phi.append(next(v for v in range(J) if v not in blocked))
        for x, adj in enumerate(near):
            for y, tag in adj:
                _check(colors[x] != colors[y], "proper coloring")
                tagset = {phi[x] ^ a for a in masks[x]}
                other = {tag ^ phi[y] ^ b for b in masks[y]}
                _check(tag not in tagset and not (tagset & other), "offset exclusions")
        for x, row in enumerate(out):
            for y, shift, slot, _, _ in row:
                # Count independently at a prescribed slot at either end.
                for h in range(d):
                    counts = Counter((thick[x][u], thick[y][u ^ shift], h ^ slot)
                                     for u in range(1 << k))
                    _check(len(counts) == 4 and set(counts.values()) == {1 << (k-2)},
                           "endpoint counts per slot")
        return out, inc, thick, phi, K, Q, J


    def _shift(pos, edge, new_base):
        _, u, h, j, g = pos
        _, a, b, c, f = edge
        return new_base, u ^ a, h ^ b, j ^ c, g ^ f


    def _positions(pos, out, thick, phi):
        x, u, h, j, g = pos
        if thick[x][u]:
            return (x, j, g), (x, j, g)
        y, _, _, t, f = out[x][h]
        return (x, j ^ phi[x], g), (y, j ^ phi[x] ^ t, g ^ f)


    def _tournament(d):
        """All 2d+1 colors, one representative per tag/spare translation orbit."""
        size = 2*d+1
        out, _, thick, phi, K, Q, _ = _graph(d, size, 4)
        bundle = Counter()
        roles = [Counter() for _ in range(4)]
        for x, row in enumerate(out):
            for edge in row:
                for u in range(K//d):
                    for h in range(d):
                        p = (x, u, h, 0, 0)
                        q = _shift(p, edge, edge[0])
                        if thick[x][u] and thick[q[0]][q[1]]:
                            continue
                        c, other = (q, p) if thick[x][u] else (p, q)
                        bundle[c[0], c[2]] += 1
                        A, B = _positions(c, out, thick, phi)
                        da, db = _positions(other, out, thick, phi)
                        for D in (da, db):
                            _check(len({A[:2], B[:2], D[:2]}) == 3, "tournament no base loops")
                        for counts, site in zip(roles, (A, B, da, db)):
                            counts[site[0]] += 1
        _check(len(bundle) == size*d and set(bundle.values()) == {Q}, "tournament bundle sizes")
        for counts in roles:
            _check(len(counts) == size and set(counts.values()) == {d*Q}, "tournament roles")
        return size*K*d


    def _run_lists(size, J, lanes, Q, d, templates):
        """Number every incident slot by a run and its subdivision index.

        Templates use bundle-source tag and spare lane zero. Any translated
        occurrence is recovered by XOR at both endpoints. Incoming and outgoing
        ranks are independent. The two ranks refer to the same transmitted run.
        """
        d_out = _SCALE*4*d**3
        used = d*Q*sum(_MULT)
        pad = d_out - used
        _check(0 < pad < d_out, "nontrivial common padding")
        for layout in (0, 1):
            lists = [[[] for _ in range(size)] for _ in (0, 1)]
            for key, (a, b, da, db) in templates.items():
                other = (da, db)[layout]
                _check(len({v[:2] for v in (a, b, other)}) == 3, "distinct bases")
                sites = dict(A=a, B=b, D=other, C=(a, b)[layout],
                             M=(a, other)[layout], N=(other, b)[layout])
                for side, group in enumerate(_GROUPS):
                    for i, (u, v) in enumerate(group):
                        src, dst = sites[u], sites[v]
                        if side == layout:
                            _check(src == dst, "absorbed edge")
                            continue
                        _check(src[:2] != dst[:2], "surviving edge has no base loop")
                        for direction, here, there in ((0, src, dst), (1, dst, src)):
                            # key includes the bundle and the CD ordinal, independent of widths.
                            ident = (key, here[1], here[2], i)
                            relative = (there[0], here[1] ^ there[1], here[2] ^ there[2])
                            lists[direction][here[0]].append((ident, relative, _MULT[i]))
            paired = {}
            for direction, endpoints in enumerate(lists):
                for x, row in enumerate(endpoints):
                    row.sort()
                    _check(len(row) == len({e[0] for e in row}) == 4*d*Q, "unique run IDs")
                    cursor = 0
                    for (key, tag, spare, i), (y, dt, dg), length in row:
                        item = (key, i)
                        if direction == 0:
                            _check(item not in paired, "unique outgoing run")
                            paired[item] = (x, y, tag ^ dt, spare ^ dg, dt, dg, cursor, length)
                        else:
                            record = paired.pop(item)
                            _check(record[:6] == (y, x, tag, spare, dt, dg)
                                   and record[7] == length, "opposite slot number and mask")
                            _check(0 <= record[6] <= used-length, "outgoing run range")
                        cursor += length
                    _check(cursor == used and cursor+pad == d_out, "degree after padding")
            _check(not paired, "paired subdivisions")
            for j in range(J):
                nxt = (j+1) % J
                _check(nxt != j and (nxt-1) % J == j, "padding endpoint")
                for g in range(lanes):
                    _check((g ^ (lanes-1)) ^ (lanes-1) == g, "spare lane translation")
        return d_out, pad


    def _full():
        d, size, lanes = 4, 2, 2
        out, inc, thick, phi, K, Q, J = _graph(d, size, lanes)
        U = K//d
        new_count = size*J*lanes
        P = new_count*K
        old_count = P*d
        seen = bytearray(old_count)

        def index(pos, slot):
            x, u, h, j, g = pos
            i = ((((x*U+u)*d+h)*J+j)*lanes+g)*d+slot
            _check(not seen[i], "each old directed arc used once")
            seen[i] = 1
            return i

        # The placement of an old vertex is fixed before any incidence is visited.
        place = {}
        for x in range(size):
            for u in range(U):
                for h in range(d):
                    for j in range(J):
                        for g in range(lanes):
                            v = (x, u, h, j, g)
                            place[v] = _positions(v, out, thick, phi)
        for layout in (0, 1):
            counts = Counter(pair[layout] for pair in place.values())
            _check(len(counts) == new_count and set(counts.values()) == {K},
                   "exact old vertex preimages")

        roles = [Counter() for _ in range(6)]
        templates = {}
        old_squares = demand_squares = 0
        statistics = Counter()
        for x in range(size):
            for s, edge in enumerate(out[x]):
                y, _, _, tag, step = edge
                for j in range(J):
                    for g in range(lanes):
                        A, B = (x, j, g), (y, j ^ tag, g ^ step)
                        tt = []
                        for u in range(U):
                            if not thick[x][u]:
                                continue
                            for h in range(d):
                                p = (x, u, h, j, g)
                                q = _shift(p, edge, y)
                                if thick[y][q[1]]:
                                    _check(place[p] == (A, A) and place[q] == (B, B),
                                           "packed thick ends")
                                    tt.append(240 + (index(p, s)*17+11) % 121)
                        pieces = _split(sum(tt), Q)
                        before = sum(b*b for b in tt)
                        after = 3*sum(b*b for b in pieces)
                        _check(len(tt) == K//4 and 4*(after-before) <= 3*Q,
                               "AB bundling and rounding")
                        old_squares += before
                        demand_squares += after
                        cd = []
                        for u in range(U):
                            if thick[x][u]:
                                continue
                            c = (x, u, s, j ^ phi[x], g)
                            _check(place[c] == (A, B), "whole C placement")
                            for k, e in enumerate(out[x]):
                                other = _shift(c, e, e[0])
                                cd.append((index(c, k), other))
                            for z, k in inc[x]:
                                p = _shift(c, out[z][k], z)
                                if thick[z][p[1]]:
                                    _check(_shift(p, out[z][k], x) == c, "incoming inverse")
                                    cd.append((index(p, k), p))
                        _check(len(cd) == Q, "CD bundle size")
                        roles[0][A] += Q
                        roles[1][B] += Q
                        for i, (wire, other) in enumerate(cd):
                            da, db = place[other]
                            is_thick = thick[other[0]][other[1]]
                            roles[2+is_thick][da] += 1
                            roles[4+is_thick][db] += 1
                            normalized = tuple((v[0], v[1] ^ j, v[2] ^ g) for v in (A, B, da, db))
                            if j == g == 0:
                                templates[x, s, i] = normalized
                            _check(templates[x, s, i] == normalized, "translated endpoint template")
                            # Lane-dependent bit widths play no part in identifiers.
                            b = (wire*11 + (wire >> 4) + 3) % 16
                            old_squares += b*b
                            demand_squares += b*b
                            statistics[pieces[i], b] += 1
        _check(all(seen) and len(place) == P, "complete arc and vertex coverage")
        for counter, target in zip(roles, (d*Q, d*Q, d*K//4, d*K//2, d*K//4, d*K//2)):
            _check(len(counter) == new_count and set(counter.values()) == {target}, "all role counts")
        d_out, pad = _run_lists(size, J, lanes, Q, d, templates)
        p, pp = F(1, P*d), F(1, new_count*d_out)
        _check(pp == p*K*d/d_out == p/_SCALE, "arc mass change")
        # Energy units here are 1/p. Swap the two CD routes to exercise both
        # strict global layout choices on genuine equality-wire realizations.
        motifs = sum(statistics.values())
        _check(motifs == new_count*d*Q and len(statistics) > 16, "nonuniform widths")
        sums = [sum(n*_routed(a, b)[i] for (a, b), n in statistics.items()) for i in range(6)]
        _check(sums[0] < sums[1] and sum(sums[:2]) <= _MARGIN*demand_squares,
               "strict choice and total supply energy")
        for flip in (0, 1):
            costs = [sums[i ^ flip] for i in (0, 1)]
            keep = min(range(2), key=lambda i: (costs[i], i))
            _check(keep == flip and 2*costs[keep] <= sum(costs), "layout choice")
            squares = sums[2+(keep ^ flip)]
            width = sums[4+(keep ^ flip)]
            L_new = squares/pp
            slack = F(motifs*sum(_MULT), 4)/pp
            _check(L_new <= costs[keep]/((1-_DELTA)*p) + slack, "regularized energy")
            _check(L_new <= _RHO*(old_squares+F(3*motifs, 4))/p + slack,
                   "full shrink recurrence")
            _check(L_new < old_squares/p, "strict gain on the path instance")
            _check(width*width <= L_new, "total outgoing bit bound")
        return old_count, motifs, new_count*d_out


    def _growth():
        checked = 0
        for d in (4, 8, 16):
            k = (2*d+1).bit_length()
            rows = [tuple(bin(c & u).count("1") % 2 for u in range(1 << k))
                    for c in range(1, 2*d+2)]
            for a, b in combinations(rows, 2):
                for shift in range(1 << k):
                    counts = [0]*4
                    for u, bit in enumerate(a):
                        counts[2*bit+b[u ^ shift]] += 1
                    _check(counts == [1 << (k-2)]*4, "all color and mask pairs")
                    checked += 1
        # Numeric checks of the logarithmic recurrence even for enormous d.
        _check(2*_RHO**16 <= 1, "illustrative 16-step decay")
        for qmin in (F(1, 5), F(1, 123), F(1, 10**6)):
            for delta in (F(1, 16), F(1, 1000)):
                C = 1/(delta*qmin)
                c = _ceiling_power(C)
                shift = c.bit_length()+1
                _check(4*C <= 1 << shift < 8*C, "next power bound")
                for j in (2, 4, 8, 32, 128, 256):
                    B = 1 << j
                    mult = 2*B*B
                    s = 0
                    logd = j
                    while mult > F(1, 4):
                        mult *= _RHO
                        logd = 3*logd + shift
                        s += 1
                    _check(logd == 3**s*j + ((3**s-1)//2)*shift, "degree recurrence")
                    _check(s <= 16*(3+2*j) and 4*mult <= 1 < 4*mult/_RHO, "shrink count")
                    if j >= 128:
                        _check(logd < 1 << (j*j), "illustrative width with B subpower")
        for kappa in (4, 64, 64**3):
            t, c, first = 8, 77, 147
            p0 = kappa**t
            energy = F(first)
            for i in range(t):
                energy = energy/4 + c*(p0//(kappa**i))**2
            r = F(4, kappa*kappa)
            _check(energy*4**t == first+4*c*p0*p0*(1-r**t)/(1-r),
                   "exact geometric sum")
        return checked


    def run():
        _parameters()
        traces = 0
        for a in (80, 81, 99, 100, 120):
            for b in (0, 1, 2, 7, 14, 15):
                for layout in (0, 1):
                    for flip in (0, 1):
                        _trace(a, b, layout, flip)
                        traces += 1
        representatives = sum(_tournament(d) for d in (4, 8, 16))
        checked = _growth()
        old, motifs, slots = _full()
        print("Packing passed —", checked, "color/shift tests,", representatives,
              "tournament orbits,", old, "old arcs,", motifs, "motifs,",
              slots, "slots per layout by runs,", traces, "bit traces")

    run()


def verify_diagonal():
    """Finite regressions for the distributed diagonal and its exponent ledger.

    Use run() or execute this module directly. All arithmetic is on integers or
    Fractions. Exhaustion is limited to the small instances specified below.
    The tests do not assume a hypothetical small universal circuit, produce a
    frozen block or verify a polynomial-time theorem by finite experimentation.
    """

    from bisect import bisect_left
    from collections import Counter
    from fractions import Fraction as F
    from itertools import combinations_with_replacement, product


    def _check(ok, name):
        if not ok:
            raise AssertionError("distributed diagonal: " + name)


    def _ceil(a, b):
        return (a + b - 1) // b


    def _root(a, k):
        """The least nonnegative integer x with x**k >= a."""
        if a < 2:
            return a
        x = 1 << _ceil(a.bit_length(), k)
        while True:
            y = ((k - 1) * x + a // (x ** (k - 1))) // k
            if y >= x:
                x += int(x ** k < a)
                _check((x - 1) ** k < a <= x ** k, "integer root")
                return x
            x = y


    def _pairings(B, lanes):
        # One local pair and one pair per offset, in Z/B x F_2^k.
        size = B * lanes
        step = size + 1
        direct = [[None] * size for _ in range(size)]
        for u, v in product(range(size), repeat=2):
            dst = B * ((u // B) ^ (v // B)) + ((u + v) % B)
            _check(direct[dst][v] is None, "offset is one-to-one")
            direct[dst][v] = u * step + 1 + v
        # Reconstruct incoming indices by working backwards on B-bit bundles.
        local = [(u * step, u * step) for u in range(size)]
        out = [tuple(range(u * step + 1, (u + 1) * step)) for u in range(size)]
        grouped = [[] for _ in range(size)]
        for lane, v in product(range(lanes), range(size)):
            old = lane ^ (v // B)
            stack = [out[B * old + b][v] for b in range(B)]
            for b in range(B):
                grouped[B * lane + b].append(stack[(b - v) % B])
        _check(grouped == direct, "cyclic absorption and lane translation")
        rows = [local[u] + out[u] + tuple(grouped[u]) for u in range(size)]
        counts = Counter(i for row in rows for i in row)
        _check(counts == Counter({i: 2 for i in range(size * step)}), "perfect pairing")
        return rows


    def _toy_table(size):
        # Bits are one pin, two local legs, size outgoing and size incoming legs.
        # g = (pin OR (left AND right)) AND all offset-pair tests.
        # The output is g AND g, with an explicit trivalent fan-out equality.
        n = 3 + 2 * size
        gates = [(1, 2, 8), (0, n, 14)]  # masks 8 = AND, 14 = OR
        for j in range(size):
            g = n + len(gates)
            gates += [(3 + j, 3 + size + j, 8 if size == 3 else 14), (g - 1, g, 8)]
        table = {}
        for bits in product((0, 1), repeat=n):
            count = 0
            # Sum every internal gate label. The remaining two labels are the
            # branches of the final copy gate. The final output is pinned to 1.
            for labels in product((0, 1), repeat=len(gates)):
                xs = bits + labels
                if all(z == ((mask >> (2 * xs[i] + xs[j])) & 1)
                       for (i, j, mask), z in zip(gates, labels)):
                    count += sum(int(labels[-1] == a == b) * (a & b)
                                 for a, b in product((0, 1), repeat=2))
            pin, left, right = bits[:3]
            value = pin | (left & right)
            for x, y in zip(bits[3:3 + size], bits[3 + size:]):
                value &= (x & y) if size == 3 else (x | y)
            _check(count == value, "unique accepting extension of circuit gates")
            table[bits] = count
        return table


    def _substitution():
        # Every B_2 gate, both pins (including coincidence), ignored arguments,
        # and an explicit binary fan-out. Count integer extensions, before parity.
        for mask, a, b in product(range(16), (0, 1), (0, 1)):
            for repeated in (False, True):
                target = (mask >> (2 * a + (a if repeated else b))) & 1
                count = 0
                for i, j, z in product((0, 1), repeat=3):
                    tie = int(a == i == j) if repeated else int((i, j) == (a, b))
                    count += tie * int(z == ((mask >> (2 * i + j)) & 1)) * z
                _check(count == target, "binary gate with trivalent attachments")
        pairs = evaluated = 0
        for B, lanes in product(range(1, 6), (1, 2, 4, 8)):
            rows = _pairings(B, lanes)
            pairs += sum(map(len, rows)) // 2
        for B, lanes in ((1, 1), (2, 1), (1, 2), (3, 1)):
            size = B * lanes
            table = _toy_table(size)
            rows = _pairings(B, lanes)
            for pins in product((0, 1), repeat=size):
                scalar = expanded = 0
                for labels in product((0, 1), repeat=size * (size + 1)):
                    a = b = 1
                    for u in range(size):
                        p = u * (size + 1)
                        a &= pins[u] | labels[p]
                        for v in range(size):
                            src = B * ((u // B) ^ (v // B)) + ((u - v) % B)
                            x = labels[p + 1 + v]
                            y = labels[src * (size + 1) + 1 + v]
                            a &= (x & y) if size == 3 else (x | y)
                        b *= table[(pins[u],) + tuple(labels[k] for k in rows[u])]
                    _check(a == b, "pointwise closed substitution")
                    scalar ^= a
                    expanded ^= b
                    evaluated += 1
                _check(scalar == expanded == int(not any(pins)), "closed parity")
        # A summed pair with no consumer has multiplicity two, even if the other
        # labels are all fixed. A unary all-ones termination preserves this count.
        _check(sum((1, 1)) % 2 == 0, "unused paired bit")
        return pairs, evaluated


    def _balance():
        cyclic = terminal = 0
        for size in range(1, 6):
            for m in range(9):
                for pins in range(m + 1):
                    for a, b in product(combinations_with_replacement(range(4), pins),
                                        combinations_with_replacement(range(4), m - pins)):
                        weights = a[::-1] + b[::-1]
                        loads = [sum(weights[u::size]) for u in range(size)]
                        _check(max(loads) - min(loads) <= max(a, default=0) + max(b, default=0),
                               "two sorted cyclic lists")
                        _check(size * max(loads) <= sum(weights) + 2 * size * max(weights, default=0),
                               "incoming pin vectors")
                        _check(all(len(weights[u::size]) <= _ceil(m, size)
                                   and len(a[u::size]) <= _ceil(pins, size)
                                   for u in range(size)), "vertex and pin counts")
                        cyclic += 1
            for k in range(1, 7):
                for weights in product(range(1, 5), repeat=k):
                    total = sum(weights)
                    loads = [0] * size
                    owners = []
                    v = 0
                    for w in weights:
                        u = (size * v) // total
                        owners.append(u)
                        loads[u] += w
                        v += w
                    _check(size * max(loads) <= total + size * max(weights), "terminal load")
                    # Each static owner transmits its local interval boundaries.
                    rebuilt = []
                    for j in range(size):
                        segment = owners[j * k // size:(j + 1) * k // size]
                        bounds = [bisect_left(segment, u) for u in range(size + 1)]
                        for u in range(size):
                            rebuilt.extend([u] * (bounds[u + 1] - bounds[u]))
                    _check(rebuilt == owners, "local ordinal boundaries")
                    terminal += 1
        return cyclic, terminal


    def _pack(chunks, width, capacity):
        result = "".join(format(len(s), "0%db" % width) + s for s in chunks)
        _check(all(len(s) < (1 << width) for s in chunks), "header fits")
        _check(len(result) <= capacity, "physical bank capacity")
        return result.ljust(capacity, "0")


    def _read(bank, width, size):
        pos, chunks = 0, []
        for _ in range(size):
            if pos + width > len(bank):
                return None
            length = int(bank[pos:pos + width], 2)
            pos += width
            if pos + length > len(bank):
                return None
            chunks.append(bank[pos:pos + length])
            pos += length
        return None if "1" in bank[pos:] else chunks


    def _relay(messages):
        size = len(messages)
        rows = [sum(map(len, row)) for row in messages]
        cols = [sum(map(len, col)) for col in zip(*messages)]
        peak = max(rows + cols)
        width = max(1, peak.bit_length())
        cap = _ceil(peak, size) + size * (width + 1)
        hop = {}
        for u, relay in product(range(size), repeat=2):
            parts = [m[relay::size] for m in messages[u]]
            _check(sum(map(len, parts)) <= _ceil(rows[u], size) + size, "first hop")
            bank = _pack(parts, width, cap)
            hop[relay, u] = _read(bank, width, size)
            _check(hop[relay, u] == parts, "first hop framing")
        for dest in range(size):
            received = []
            for relay in range(size):
                parts = [hop[relay, u][dest] for u in range(size)]
                _check(sum(map(len, parts)) <= _ceil(cols[dest], size) + size, "second hop")
                bank = _pack(parts, width, cap)
                received.append(_read(bank, width, size))
                _check(received[-1] == parts, "second hop framing")
            for u in range(size):
                length = sum(len(x[u]) for x in received)
                word = "".join(received[i % size][u][i // size] for i in range(length))
                _check(word == messages[u][dest], "cyclic relay reconstruction")


    def _routing():
        # For every bit string in these slot formats, every valid decoding must
        # re-encode as the same bit string, even for an all-empty list.
        checked = exchanges = 0
        for size, width, cap in ((1, 1, 3), (2, 2, 8), (3, 2, 12)):
            for i in range(1 << cap):
                bank = format(i, "0%db" % cap)
                chunks = _read(bank, width, size)
                if chunks is not None:
                    _check(_pack(chunks, width, cap) == bank, "canonical padding")
                checked += 1
        for words in product(("", "0", "1", "10"), repeat=4):
            _relay((words[:2], words[2:]))
            exchanges += 1
        for size in range(1, 13):
            for pattern in range(3):
                def word(u, v):
                    if (pattern == 0 and u) or (pattern == 1 and v):
                        return ""
                    return ("10110" * (size + 1))[:(13 * u + 7 * v + 3) % (4 * size + 1)]
                _relay([[word(u, v) for v in range(size)] for u in range(size)])
                exchanges += 1
        return checked, exchanges


    def _branch_check():
        # Two processors, one broadcast, one score reply, one label and padding.
        # A history h fixes the local score difference at each processor.
        # The root checks that the layout minimizes the sum, choosing 0 on ties.
        # A terminal site enumerates a hidden two-bit label for its parity.
        def factor(side, h, layout, x, seed, hidden):
            key = side + 3 * h + 7 * layout + 11 * x + seed
            return int((key * (hidden + 1) + hidden * hidden) % 7 < 3)

        def parity(side, h, layout, x, seed):
            return sum(factor(side, h, layout, x, seed, i) for i in range(4)) % 2

        checked = 0
        outcomes, widths = set(), set()
        for seed in range(7):
            expect = Counter()
            for h in (0, 1):
                # The two layouts have combined scores h and (seed+h) mod 2.
                layout = min((0, 1), key=lambda j: ((seed + h) % 2 if j else h))
                width = h + layout
                widths.add(width)
                for x in range(1 << width):
                    # Direct global contraction, independent of local enumeration.
                    whole = sum(factor(0, h, layout, x, seed, i)
                                * factor(1, h, layout, x, seed, j)
                                for i, j in product(range(4), repeat=2))
                    if whole % 2:
                        expect[h, layout, x] += 1
            extra = 0
            seen = Counter()
            for bits in product((0, 1), repeat=13):
                checked += 1
                branch, h, layout, hi, lo, pad, sent, hh, ll, reply, a, b, tail = bits
                # The sender checks the broadcast. The receiver uses only the
                # received history and layout, and sends its own score.
                if pad or tail or sent != branch:
                    continue
                if not branch:
                    extra += int(not any(bits))
                    continue
                x, y = 2 * hi + lo, 2 * a + b
                root = (h == hh and layout == ll and x == y
                        and layout == int((seed + h) % 2 < reply)
                        and x < (1 << (h + layout)) and parity(0, h, layout, x, seed))
                other = (sent and reply == hh and y < (1 << (hh + ll))
                         and parity(1, hh, ll, y, seed))
                if root and other:
                    seen[h, layout, x] += 1
            _check(extra == 1 and seen == expect, "unique history and extra branch")
            z = sum(expect.values()) % 2
            _check((extra + sum(seen.values())) % 2 == 1 - z, "parity flip")
            outcomes.add(z)
        _check(outcomes == {0, 1}, "both values of the simulated scalar")
        _check(widths == {0, 1, 2}, "all variable label widths")
        return checked


    def _budgets():
        # Q=2^(D0 t) covers a fixed block's record and connectivity growth.
        # Check a loose ledger allowing four Q factors per short record/list,
        # private bit count (B+1)Q^2, as well as rounding at concrete scales.
        q, alpha, delta = F(1, 128), F(1, 8), F(1, 16)
        cases = 0
        for D0 in (1, 2, 3, 10, 10**6, 10**256 - 1):
            z = F(1, 128 * D0)
            eta = z / 2
            lane = z * D0
            max_R = 4 + alpha + lane
            _check(0 < z and lane == q and max_R < 5, "lane and processor exponents")
            # (m/R)(H+r L) Q^4 polylog H normalized by n H^(-delta).
            plan = eta - alpha + 4 * q + delta
            _check(plan <= -F(7, 256), "prefix slack")
            _check(delta - 4 * q == F(1, 32), "replicated pin slack")
            _check(eta - alpha < -delta, "history slack")
            _check(alpha + 2 * q == F(9, 64) < F(1, 4), "private bits")
            _check(eta - z == -z / 2 < 0, "shared width decay")
            _check(2 * max_R + 1 < 11, "two-hop header exponent")
            cases += 1

        for H in (128, 129, 255, 256, 511, 512, 1024, 2048, 4096):
            for n in ((1 << (H - 1)) + 1, (1 << H) - 1, 1 << H):
                _check((n - 1).bit_length() == H, "ceiling log")
                A0 = _root(_ceil(n ** 16, H), 16)
                _check((A0 - 1) ** 16 * H < n ** 16 <= A0 ** 16 * H, "prefix ceiling")
                B, r = _root(H, 8), 1 << ((H ** 4 - 1).bit_length())
                R = B * r  # t=0 at these concrete n
                width, rem = divmod(n - A0 - 2 * (n // 10), 2 * R)
                A = A0 + rem
                _check(A0 <= A < A0 + 2 * R, "prefix plus spare bits")
                _check(A + 2 * (n // 10) + 2 * R * width == n, "physical budget")
                _check(100 * R * width >= n and 100 * R * H < width, "bank and header room")
                _check((1 << _root(H, 4)) * n ** 20 < n ** 200, "clock")
                cases += 1

        # H may itself be enormous. Compare H-powers directly without allocating
        # n-bit vectors. Include exact threshold neighbors for t=floor(z log H).
        for D0 in (1, 2, 5):
            for e in (1024 * D0, 1664 * D0):
                for H in ((1 << e) - 1, 1 << e, (1 << e) + 1):
                    t = (H.bit_length() - 1) // (128 * D0)
                    Q = 1 << (D0 * t)
                    _check(Q ** 128 <= H < (Q << D0) ** 128, "floor block count")
                    B = _root(H, 8)
                    L = 1 << (max(1, D0 - 1) * t)
                    r = 1 << ((H ** 4 - 1).bit_length())
                    R = B * L * r
                    _check(L <= Q and H ** 4 <= r < 2 * H ** 4 and R <= H ** 5, "scale bounds")
                    _check(((B + 1) * Q ** 2) ** 4 < H, "private clock bits")
                    # ceil(log2 H) bounds the scale of one short integer.
                    ell = (H - 1).bit_length()
                    m_over_n = 1 << _ceil(ell, 256 * D0)
                    plan = m_over_n * (H + r * L) * Q ** 4 * (ell + 1)
                    _check(plan * _root(H, 16) < R, "normalized plan leading term")
                    _check(Q ** 64 < H and 2 * m_over_n < (1 << t), "pin and wire examples")
                    # H^(1/4)/log n <= H^(1/4)/(H-1) <= 2/H^(3/4).
                    _check(H <= 2 * (H - 1) and H < (H - 1) ** 4, "subpolynomial enumeration")
                    cases += 1
        return cases


    def run():
        pairs, assignments = _substitution()
        cyclic, terminal = _balance()
        frames, exchanges = _routing()
        transcripts = _branch_check()
        scales = _budgets()
        print(f"diagonal: {pairs} pairs, {assignments} substitutions, "
              f"{cyclic} cyclic and {terminal} terminal schedules, "
              f"{frames} frames, {exchanges} exchanges, "
              f"{transcripts} transcripts, {scales} budget cases")

    run()


TESTS = {
    "car": verify_car,
    "motif": verify_motif,
    "nested": verify_nested,
    "tag": verify_tag,
    "flow": verify_flow,
    "packing": verify_packing,
    "diagonal": verify_diagonal,
}


def main():
    selected = sys.argv[1:] or list(TESTS)
    if selected == ["--help"]:
        print("Optional test names |", " ".join(TESTS))
        return
    if any(name not in TESTS for name in selected):
        raise SystemExit("Choose from " + ", ".join(TESTS))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in selected:
            print("Checking", name, flush=True)
            TESTS[name]()
    print("PASS |", len(selected), "exact finite test groups")
    print("Scope | Finite checks and symbolic identities only. See the proof for the general result.")


if __name__ == "__main__":
    main()
