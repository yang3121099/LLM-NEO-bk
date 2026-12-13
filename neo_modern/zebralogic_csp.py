"""Deterministic, unique-solution-certified ZebraLogic-CSP-500 benchmark generator and verifier."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ZEBRALOGIC_CSP_500_ASSET_PATH = Path(__file__).resolve().parent / "assets" / "zebralogic_csp_500.jsonl"
# Updated immediately after freezing assets/zebralogic_csp_500.jsonl
ZEBRALOGIC_CSP_500_SHA256 = "4dc2ec28cf99ca481ffb6d0183bd41bcab6bfd3bccaf5db534c5868da3988519"

_CATEGORY_POOLS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Color", ("Red", "Blue", "Green", "Yellow", "White", "Purple")),
    ("Pet", ("Dog", "Cat", "Bird", "Fish", "Rabbit", "Horse")),
    ("Drink", ("Coffee", "Tea", "Milk", "Juice", "Water", "Cocoa")),
    ("Name", ("Alice", "Bob", "Carol", "David", "Emma", "Frank")),
    ("Fruit", ("Apple", "Banana", "Cherry", "Grape", "Lemon", "Peach")),
    ("Sport", ("Tennis", "Soccer", "Chess", "Golf", "Rowing", "Boxing")),
]

Clue = Tuple[Any, ...]


def _propagate(
    n: int,
    n_cats: int,
    domains: List[List[int]],
    clues: Sequence[Clue],
) -> bool:
    """Propagate bitmask constraints and per-category all-different/hidden-singles to fixpoint."""
    full_mask = (1 << n) - 1
    changed = True
    while changed:
        changed = False
        # 1. Clue constraints
        for clue in clues:
            kind = clue[0]
            if kind == "at":
                _, c, v, h = clue
                new_m = domains[c][v] & (1 << h)
                if new_m == 0:
                    return False
                if new_m != domains[c][v]:
                    domains[c][v] = new_m
                    changed = True
            elif kind == "not_at":
                _, c, v, h = clue
                new_m = domains[c][v] & ~(1 << h)
                if new_m == 0:
                    return False
                if new_m != domains[c][v]:
                    domains[c][v] = new_m
                    changed = True
            elif kind == "same":
                _, c1, v1, c2, v2 = clue
                m = domains[c1][v1] & domains[c2][v2]
                if m == 0:
                    return False
                if m != domains[c1][v1]:
                    domains[c1][v1] = m
                    changed = True
                if m != domains[c2][v2]:
                    domains[c2][v2] = m
                    changed = True
            elif kind == "not_same":
                _, c1, v1, c2, v2 = clue
                m1, m2 = domains[c1][v1], domains[c2][v2]
                if m1 & (m1 - 1) == 0:
                    new_m2 = m2 & ~m1
                    if new_m2 == 0:
                        return False
                    if new_m2 != m2:
                        domains[c2][v2] = new_m2
                        changed = True
                if m2 & (m2 - 1) == 0:
                    new_m1 = m1 & ~m2
                    if new_m1 == 0:
                        return False
                    if new_m1 != m1:
                        domains[c1][v1] = new_m1
                        changed = True
            elif kind == "left_of":
                _, c1, v1, c2, v2 = clue
                m1, m2 = domains[c1][v1], domains[c2][v2]
                max2 = m2.bit_length() - 1
                min1 = (m1 & -m1).bit_length() - 1
                allowed1 = ((1 << max2) - 1) if max2 > 0 else 0
                allowed2 = full_mask & ~((1 << (min1 + 1)) - 1)
                nm1 = m1 & allowed1
                nm2 = m2 & allowed2
                if nm1 == 0 or nm2 == 0:
                    return False
                if nm1 != m1:
                    domains[c1][v1] = nm1
                    changed = True
                if nm2 != m2:
                    domains[c2][v2] = nm2
                    changed = True
            elif kind == "direct_left":
                _, c1, v1, c2, v2 = clue
                m1, m2 = domains[c1][v1], domains[c2][v2]
                nm1 = m1 & (m2 >> 1)
                nm2 = m2 & ((m1 << 1) & full_mask)
                if nm1 == 0 or nm2 == 0:
                    return False
                if nm1 != m1:
                    domains[c1][v1] = nm1
                    changed = True
                if nm2 != m2:
                    domains[c2][v2] = nm2
                    changed = True
            elif kind == "next_to":
                _, c1, v1, c2, v2 = clue
                m1, m2 = domains[c1][v1], domains[c2][v2]
                nm1 = m1 & (((m2 << 1) | (m2 >> 1)) & full_mask)
                nm2 = m2 & (((m1 << 1) | (m1 >> 1)) & full_mask)
                if nm1 == 0 or nm2 == 0:
                    return False
                if nm1 != m1:
                    domains[c1][v1] = nm1
                    changed = True
                if nm2 != m2:
                    domains[c2][v2] = nm2
                    changed = True
            elif kind == "dist2":
                _, c1, v1, c2, v2 = clue
                m1, m2 = domains[c1][v1], domains[c2][v2]
                nm1 = m1 & (((m2 << 2) | (m2 >> 2)) & full_mask)
                nm2 = m2 & (((m1 << 2) | (m1 >> 2)) & full_mask)
                if nm1 == 0 or nm2 == 0:
                    return False
                if nm1 != m1:
                    domains[c1][v1] = nm1
                    changed = True
                if nm2 != m2:
                    domains[c2][v2] = nm2
                    changed = True

        # 2. Per-category all-different + hidden singles
        for c in range(n_cats):
            fixed_mask = 0
            for v in range(n):
                mv = domains[c][v]
                if mv == 0:
                    return False
                if mv & (mv - 1) == 0:
                    if fixed_mask & mv:
                        return False
                    fixed_mask |= mv
            for v in range(n):
                mv = domains[c][v]
                if mv & (mv - 1) != 0:
                    nm = mv & ~fixed_mask
                    if nm == 0:
                        return False
                    if nm != mv:
                        domains[c][v] = nm
                        changed = True
            # Hidden single per house h
            for h in range(n):
                bit = 1 << h
                holder = -1
                count_h = 0
                for v in range(n):
                    if domains[c][v] & bit:
                        holder = v
                        count_h += 1
                        if count_h > 1:
                            break
                if count_h == 0:
                    return False
                if count_h == 1 and domains[c][holder] != bit:
                    domains[c][holder] = bit
                    changed = True
    return True


def _verify_complete_assignment(
    n: int,
    domains: List[List[int]],
    clues: Sequence[Clue],
) -> bool:
    pos = [[(domains[c][v]).bit_length() - 1 for v in range(len(domains[c]))] for c in range(len(domains))]
    for clue in clues:
        k = clue[0]
        if k == "at":
            _, c, v, h = clue
            if pos[c][v] != h:
                return False
        elif k == "not_at":
            _, c, v, h = clue
            if pos[c][v] == h:
                return False
        elif k == "same":
            _, c1, v1, c2, v2 = clue
            if pos[c1][v1] != pos[c2][v2]:
                return False
        elif k == "not_same":
            _, c1, v1, c2, v2 = clue
            if pos[c1][v1] == pos[c2][v2]:
                return False
        elif k == "left_of":
            _, c1, v1, c2, v2 = clue
            if not (pos[c1][v1] < pos[c2][v2]):
                return False
        elif k == "direct_left":
            _, c1, v1, c2, v2 = clue
            if pos[c1][v1] + 1 != pos[c2][v2]:
                return False
        elif k == "next_to":
            _, c1, v1, c2, v2 = clue
            if abs(pos[c1][v1] - pos[c2][v2]) != 1:
                return False
        elif k == "dist2":
            _, c1, v1, c2, v2 = clue
            if abs(pos[c1][v1] - pos[c2][v2]) != 2:
                return False
    return True


_POPCOUNT = tuple(bin(i).count("1") for i in range(128))


def count_csp_solutions(
    n: int,
    n_cats: int,
    clues: Sequence[Clue],
    *,
    limit: int = 2,
) -> Tuple[int, int]:
    """
    Exact forward-checking MRV backtracking solver returning `(num_solutions_capped_at_limit, branches)`.
    """
    full = (1 << n) - 1
    init_dom = [[full for _ in range(n)] for _ in range(n_cats)]
    if not _propagate(n, n_cats, init_dom, clues):
        return 0, 0

    sol_count = 0
    branches = 0

    def _dfs(dom: List[List[int]]) -> None:
        nonlocal sol_count, branches
        if sol_count >= limit:
            return
        best_c = -1
        best_v = -1
        best_cnt = n + 1
        for c in range(n_cats):
            for v in range(n):
                cnt = _POPCOUNT[dom[c][v]]
                if 1 < cnt < best_cnt:
                    best_cnt = cnt
                    best_c = c
                    best_v = v
                    if cnt == 2:
                        break
            if best_cnt == 2:
                break
        if best_c == -1:
            if _verify_complete_assignment(n, dom, clues):
                sol_count += 1
            return

        mask = dom[best_c][best_v]
        for h in range(n):
            if not (mask & (1 << h)):
                continue
            if sol_count >= limit:
                return
            branches += 1
            nxt = [row[:] for row in dom]
            nxt[best_c][best_v] = 1 << h
            if _propagate(n, n_cats, nxt, clues):
                _dfs(nxt)

    _dfs(init_dom)
    return sol_count, branches


def _render_clue(clue: Clue, cat_vals: Sequence[Sequence[str]]) -> str:
    k = clue[0]
    if k == "at":
        _, c, v, h = clue
        return f"{cat_vals[c][v]} is in House {h + 1}."
    if k == "not_at":
        _, c, v, h = clue
        return f"{cat_vals[c][v]} is not in House {h + 1}."
    if k == "same":
        _, c1, v1, c2, v2 = clue
        return f"The house with {cat_vals[c1][v1]} also has {cat_vals[c2][v2]}."
    if k == "not_same":
        _, c1, v1, c2, v2 = clue
        return f"{cat_vals[c1][v1]} and {cat_vals[c2][v2]} are not in the same house."
    if k == "left_of":
        _, c1, v1, c2, v2 = clue
        return f"{cat_vals[c1][v1]} is strictly to the left of {cat_vals[c2][v2]} (lower house number)."
    if k == "direct_left":
        _, c1, v1, c2, v2 = clue
        return f"{cat_vals[c1][v1]} is immediately to the left of {cat_vals[c2][v2]}."
    if k == "next_to":
        _, c1, v1, c2, v2 = clue
        return f"{cat_vals[c1][v1]} and {cat_vals[c2][v2]} are in adjacent houses."
    if k == "dist2":
        _, c1, v1, c2, v2 = clue
        return f"There is exactly one house between {cat_vals[c1][v1]} and {cat_vals[c2][v2]}."
    raise ValueError(f"Unknown clue type: {clue!r}")


def _generate_one_puzzle(
    puzzle_id: str,
    n_houses: int,
    m_cols: int,
    difficulty_tier: str,
    rng: random.Random,
) -> Dict[str, Any]:
    """Generate a minimal unique-solution (`num_solutions == 1`) Zebra puzzle."""
    n_cats = m_cols - 1
    chosen_cats = rng.sample(_CATEGORY_POOLS, n_cats)
    cat_names = [c[0] for c in chosen_cats]
    cat_vals: List[List[str]] = []
    # house_of[c][v] = house index h in 0..n_houses-1
    house_of: List[List[int]] = []
    grid_rows: List[List[str]] = [[str(h + 1)] for h in range(n_houses)]

    for c_idx, (_, pool) in enumerate(chosen_cats):
        vals = rng.sample(list(pool), n_houses)
        perm = list(range(n_houses))
        rng.shuffle(perm)
        cat_vals.append(vals)
        h_map = [0] * n_houses
        for h, v_idx in enumerate(perm):
            h_map[v_idx] = h
            grid_rows[h].append(vals[v_idx])
        house_of.append(h_map)

    # Build candidate clue pool weighted by target difficulty tier
    direct_clues: List[Clue] = []
    neg_clues: List[Clue] = []
    rel_clues: List[Clue] = []

    for c in range(n_cats):
        for v in range(n_houses):
            h_true = house_of[c][v]
            direct_clues.append(("at", c, v, h_true))
            for h in range(n_houses):
                if h != h_true:
                    neg_clues.append(("not_at", c, v, h))

    for c1 in range(n_cats):
        for v1 in range(n_houses):
            h1 = house_of[c1][v1]
            for c2 in range(n_cats):
                for v2 in range(n_houses):
                    if c1 == c2 and v1 >= v2:
                        continue
                    h2 = house_of[c2][v2]
                    if c1 < c2 and h1 == h2:
                        rel_clues.append(("same", c1, v1, c2, v2))
                    if c1 < c2 and h1 != h2:
                        neg_clues.append(("not_same", c1, v1, c2, v2))
                    if h1 + 1 == h2:
                        rel_clues.append(("direct_left", c1, v1, c2, v2))
                    if h1 < h2 and (c1 < c2 or v1 < v2):
                        rel_clues.append(("left_of", c1, v1, c2, v2))
                    if abs(h1 - h2) == 1 and (c1 < c2 or v1 < v2):
                        rel_clues.append(("next_to", c1, v1, c2, v2))
                    if abs(h1 - h2) == 2 and (c1 < c2 or v1 < v2):
                        rel_clues.append(("dist2", c1, v1, c2, v2))

    rng.shuffle(direct_clues)
    rng.shuffle(neg_clues)
    rng.shuffle(rel_clues)

    if difficulty_tier == "easy":
        ordered_pool = rel_clues[: max(4, n_houses * 2)] + direct_clues + neg_clues[:4]
    elif difficulty_tier == "medium":
        ordered_pool = rel_clues + neg_clues[: max(4, n_houses * 2)] + direct_clues[:2]
    else:
        ordered_pool = rel_clues + neg_clues[: max(6, n_houses * 3)] + direct_clues[:2]

    chosen: List[Clue] = []
    # Greedily add clues until unique solution reached
    for cl in ordered_pool:
        if cl in chosen:
            continue
        chosen.append(cl)
        nsol, _ = count_csp_solutions(n_houses, n_cats, chosen, limit=2)
        if nsol == 1:
            break
    else:
        for cl in direct_clues:
            if cl not in chosen:
                chosen.append(cl)
                nsol, _ = count_csp_solutions(n_houses, n_cats, chosen, limit=2)
                if nsol == 1:
                    break

    # Redundancy pruning in reverse preference order (prune direct clues first so relational clues dominate!)
    prune_order = list(range(len(chosen)))
    prune_order.sort(key=lambda idx: 0 if chosen[idx][0] in ("at", "not_at") else 1)
    kept_flags = [True] * len(chosen)
    for idx in prune_order:
        kept_flags[idx] = False
        sub = [chosen[i] for i, k in enumerate(kept_flags) if k]
        nsol, _ = count_csp_solutions(n_houses, n_cats, sub, limit=2)
        if nsol != 1:
            kept_flags[idx] = True

    final_clues = [chosen[i] for i, k in enumerate(kept_flags) if k]
    rng.shuffle(final_clues)
    nsol_final, branches = count_csp_solutions(n_houses, n_cats, final_clues, limit=2)
    assert nsol_final == 1, f"Failed to certify unique solution for {puzzle_id}"

    header = ["House"] + cat_names
    domain_desc = ", ".join(f"{cname}: {{{', '.join(sorted(cvals))}}}" for cname, cvals in zip(cat_names, cat_vals))
    clue_lines = "\n".join(f"{idx + 1}. {_render_clue(cl, cat_vals)}" for idx, cl in enumerate(final_clues))
    question = (
        f"There are {n_houses} houses in a row, numbered 1 to {n_houses} from left to right. "
        f"Each house has a unique value for each attribute ({domain_desc}).\n"
        f"Clues:\n{clue_lines}"
    )
    return {
        "id": puzzle_id,
        "size": f"{n_houses}*{m_cols}",
        "difficulty_tier": difficulty_tier,
        "n_clues": len(final_clues),
        "csp_branches": branches,
        "num_solutions": nsol_final,
        "question": question,
        "solution": {"header": header, "rows": grid_rows},
    }


def generate_zebralogic_csp_500(
    out_path: str | Path = ZEBRALOGIC_CSP_500_ASSET_PATH,
    *,
    seed: int = 20270500,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Generate the exact 500-puzzle `ZebraLogic-CSP-500` offline benchmark stratified jointly by grid size
    and clue complexity:
      - `easy`   (170): 85 of 2x3 + 85 of 3x3
      - `medium` (170): 85 of 3x4 + 85 of 4x3
      - `hard`   (160): 80 of 4x4 + 80 of 5x4
    """
    rng = random.Random(seed)
    plan: List[Tuple[str, int, int, int]] = [
        ("easy", 2, 3, 85),
        ("easy", 3, 3, 85),
        ("medium", 3, 4, 85),
        ("medium", 4, 3, 85),
        ("hard", 4, 4, 80),
        ("hard", 5, 4, 80),
    ]
    items: List[Dict[str, Any]] = []
    counter = 0
    for tier, nh, mc, cnt in plan:
        for _ in range(cnt):
            counter += 1
            pid = f"zl_csp_{counter:03d}_{tier}_{nh}x{mc}"
            items.append(_generate_one_puzzle(pid, nh, mc, tier, rng))

    out_f = Path(out_path)
    out_f.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n"
    out_f.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(out_f.read_bytes()).hexdigest()
    return items, digest


def compute_file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    puzzles, sha = generate_zebralogic_csp_500()
    print(f"Generated {len(puzzles)} unique-solution ZebraLogic-CSP-500 puzzles -> sha256={sha}")
