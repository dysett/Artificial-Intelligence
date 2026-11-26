"""Self-contained depth-limited Minimax with Alpha-Beta pruning."""

from dataclasses import dataclass
from math import inf
from random import Random
from threading import Event
from time import perf_counter
from typing import Callable, Literal

from .constants import (
    AI, AI_THREE_WEIGHT, AI_TWO_WEIGHT, CENTER_COLUMN, CENTER_WEIGHT,
    COLUMNS, CONNECT, DRAW_SCORE, EMPTY, FOUR_WEIGHT, HUMAN,
    HUMAN_THREE_WEIGHT, HUMAN_TWO_WEIGHT, MOVE_ORDER, ROWS, WIN_SCORE,
    EASY_CANDIDATE_COUNT, EASY_MISTAKE_CHANCE, EASY_SCORE_TOLERANCE,
    PROGRESS_INTERVAL,
)
from .game import Board, WINDOWS


@dataclass(frozen=True)
class SearchStats:
    depth: int
    nodes: int
    cutoffs: int
    elapsed_ms: float
    score: int
    cache_hits: int = 0


Bound = Literal["exact", "upper", "lower"]


@dataclass(frozen=True)
class Candidate:
    column: int
    score: int
    line: tuple[int, ...]
    bound: Bound = "exact"


@dataclass(frozen=True)
class SearchProgress:
    depth: int
    target_depth: int
    nodes: int
    cutoffs: int
    elapsed_ms: float
    cache_hits: int
    candidates: tuple[Candidate, ...]
    current_column: int | None


@dataclass(frozen=True)
class SearchResult:
    column: int | None
    stats: SearchStats
    candidates: tuple[Candidate, ...] = ()
    reason: str = "best"


@dataclass(frozen=True)
class _CacheEntry:
    depth: int
    score: int
    bound: Bound
    line: tuple[int, ...]


class SearchCancelled(Exception):
    """Cooperative cancellation on restart, settings change, or exit."""


class _TimeLimit(Exception):
    """Keep the last completely searched depth when the budget expires."""


def evaluate_window(window: tuple[int, ...]) -> int:
    ai_count = window.count(AI)
    human_count = window.count(HUMAN)
    empty_count = window.count(EMPTY)
    if ai_count == CONNECT:
        return FOUR_WEIGHT
    if human_count == CONNECT:
        return -FOUR_WEIGHT
    if ai_count == 3 and empty_count == 1:
        return AI_THREE_WEIGHT
    if ai_count == 2 and empty_count == 2:
        return AI_TWO_WEIGHT
    if human_count == 3 and empty_count == 1:
        return -HUMAN_THREE_WEIGHT
    if human_count == 2 and empty_count == 2:
        return -HUMAN_TWO_WEIGHT
    return DRAW_SCORE


def _evaluate(cells: list[list[int]]) -> int:
    center = sum(row[CENTER_COLUMN] == AI for row in cells) * CENTER_WEIGHT
    return center + sum(evaluate_window(tuple(cells[r][c] for r, c in window))
                        for window in WINDOWS)


def evaluate(board: Board) -> int:
    """Score all 69 four-cell windows, plus control of the center column."""
    return _evaluate([list(row) for row in board.cells])


def _wins_at(cells: list[list[int]], row: int, col: int, player: int) -> bool:
    """Only a line crossing the most recent token can be a new win."""
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for direction in (-1, 1):
            r, c = row + direction * dr, col + direction * dc
            while 0 <= r < ROWS and 0 <= c < COLUMNS and cells[r][c] == player:
                count += 1
                r += direction * dr
                c += direction * dc
        if count >= CONNECT:
            return True
    return False


def choose_move(
    board: Board, depth: int, cancel: Event | None = None, *,
    variety: bool = False, iterative: bool = False,
    time_limit: float | None = None,
    progress: Callable[[SearchProgress], None] | None = None,
    rng: Random | None = None,
) -> SearchResult:
    """Choose an AI move without modifying the caller's board.

    MAX is AI, MIN is human. A faster win has a larger score; a later
    unavoidable loss is preferred. Alpha/Beta are bounds, not heuristics.
    A single private copy is changed and restored for every search branch.
    """
    if depth < 1:
        raise ValueError("Search depth must be positive")
    if time_limit is not None and time_limit <= 0:
        raise ValueError("Time limit must be positive")
    if time_limit is not None and not iterative:
        raise ValueError("A time budget requires iterative deepening")
    started = perf_counter()
    nodes = 0
    cutoffs = 0
    cache_hits = 0
    completed_depth = 0
    current_depth = depth
    current_column: int | None = None
    candidates: list[Candidate] = []
    last_progress = started
    cache: dict[tuple[int, int, int], _CacheEntry] = {}
    cells = [list(row) for row in board.cells]
    next_rows = [sum(board.cells[r][c] == EMPTY for r in range(ROWS)) - 1
                 for c in range(COLUMNS)]
    ai_bits = sum(1 << (r * COLUMNS + c) for r in range(ROWS)
                  for c in range(COLUMNS) if cells[r][c] == AI)
    human_bits = sum(1 << (r * COLUMNS + c) for r in range(ROWS)
                     for c in range(COLUMNS) if cells[r][c] == HUMAN)

    def publish(force: bool = False) -> None:
        nonlocal last_progress
        now = perf_counter()
        if progress is not None and (force or now - last_progress >= PROGRESS_INTERVAL):
            progress(SearchProgress(current_depth, depth, nodes, cutoffs,
                                    (now - started) * 1000, cache_hits,
                                    tuple(candidates), current_column))
            last_progress = now

    def check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise SearchCancelled()
        # Always finish depth one to guarantee a legal fallback. Its tactical
        # check also guarantees an immediate win/block under a tiny budget.
        if (completed_depth and time_limit is not None
                and perf_counter() - started >= time_limit):
            raise _TimeLimit()

    def result(column: int | None, score: int,
               choices: tuple[Candidate, ...] = (), reason: str = "best") -> SearchResult:
        return SearchResult(column, SearchStats(
            completed_depth or depth, nodes, cutoffs,
            (perf_counter() - started) * 1000, score, cache_hits), choices, reason)

    def minimax(remaining: int, player: int, alpha: float, beta: float,
                ply: int, last: tuple[int, int, int],
                ai_key: int, human_key: int) -> tuple[int, tuple[int, ...]]:
        nonlocal nodes, cutoffs, cache_hits
        check_cancel()
        nodes += 1
        publish()
        if _wins_at(cells, *last):
            return (WIN_SCORE - ply if last[2] == AI else -WIN_SCORE + ply), ()
        moves = [col for col in MOVE_ORDER if next_rows[col] >= 0]
        if not moves:
            return DRAW_SCORE, ()
        key = (ai_key, human_key, player)
        cached = cache.get(key)
        original_alpha, original_beta = alpha, beta
        if cached is not None and cached.depth == remaining:
            cache_hits += 1
            if (cached.bound == "exact"
                    or (cached.bound == "lower" and cached.score >= beta)
                    or (cached.bound == "upper" and cached.score <= alpha)):
                return cached.score, cached.line
        # An older iteration's best move is useful for ordering, but its score
        # must never replace a deeper search.
        if cached is not None and cached.line and cached.line[0] in moves:
            moves.remove(cached.line[0])
            moves.insert(0, cached.line[0])
        if remaining == 0:
            score = _evaluate(cells)
            cache[key] = _CacheEntry(0, score, "exact", ())
            return score, ()

        # A win on this turn is the optimal terminal result for that player.
        # Find it before expanding less promising children, within the depth.
        for col in moves:
            row = next_rows[col]
            cells[row][col] = player
            try:
                immediate = _wins_at(cells, row, col, player)
            finally:
                cells[row][col] = EMPTY
            if immediate:
                nodes += 1
                score = WIN_SCORE - ply - 1 if player == AI else -WIN_SCORE + ply + 1
                cache[key] = _CacheEntry(remaining, score, "exact", (col,))
                return score, (col,)

        maximizing = player == AI
        best_score = -inf if maximizing else inf
        best_line: tuple[int, ...] = ()
        for col in moves:
            row = next_rows[col]
            cells[row][col] = player
            next_rows[col] -= 1
            try:
                bit = 1 << (row * COLUMNS + col)
                score, line = minimax(remaining - 1, HUMAN if maximizing else AI,
                                      alpha, beta, ply + 1, (row, col, player),
                                      ai_key | bit if maximizing else ai_key,
                                      human_key if maximizing else human_key | bit)
            finally:
                cells[row][col] = EMPTY
                next_rows[col] += 1
            if (maximizing and score > best_score) or (not maximizing and score < best_score):
                best_score, best_line = score, (col,) + line
            if maximizing:
                alpha = max(alpha, best_score)
            else:
                beta = min(beta, best_score)
            if alpha >= beta:
                cutoffs += 1
                break
        bound: Bound = ("upper" if best_score <= original_alpha else
                        "lower" if best_score >= original_beta else "exact")
        cache[key] = _CacheEntry(remaining, int(best_score), bound, best_line)
        return int(best_score), best_line

    check_cancel()
    winner = board.winner
    if winner is not None or board.is_draw:
        nodes = 1
        return result(None, WIN_SCORE if winner == AI else -WIN_SCORE if winner == HUMAN else DRAW_SCORE)

    legal = board.legal_moves()
    # Tactical safety also applies to the depth-one fallback and easy variety.
    winning = [col for col in legal if board.drop(col, AI).winner == AI]
    threats = [col for col in legal if board.drop(col, HUMAN).winner == HUMAN]
    if winning:
        check_cancel()
        completed_depth = current_depth = 1
        nodes = 2
        selected = Candidate(winning[0], WIN_SCORE - 1, (winning[0],))
        candidates = [selected]
        current_column = None
        publish(force=True)
        return result(selected.column, selected.score, (selected,), "win")
    best_choices: tuple[Candidate, ...] = ()
    selected: Candidate | None = None
    for current_depth in (range(1, depth + 1) if iterative else (depth,)):
        candidates = []
        alpha = -inf
        nodes += 1  # The root of this iteration.
        try:
            for col in legal:
                check_cancel()
                current_column = col
                publish(force=True)
                row = next_rows[col]
                cells[row][col] = AI
                next_rows[col] -= 1
                # Easy candidates need exact values to choose among them.
                root_alpha = -inf if variety else alpha
                try:
                    score, line = minimax(current_depth - 1, HUMAN, root_alpha,
                                          inf, 1, (row, col, AI),
                                          ai_bits | (1 << (row * COLUMNS + col)), human_bits)
                finally:
                    cells[row][col] = EMPTY
                    next_rows[col] += 1
                candidates.append(Candidate(col, score, (col,) + line,
                                            "upper" if score <= root_alpha else "exact"))
                alpha = max(alpha, score)
                publish(force=True)
        except _TimeLimit:
            break
        completed_depth = current_depth
        best_choices = tuple(candidates)
        selected = max(candidates, key=lambda candidate: candidate.score)
        if len(threats) == 1:
            selected = next(candidate for candidate in candidates if candidate.column == threats[0])
        if abs(selected.score) >= WIN_SCORE - current_depth:
            break  # A proven result cannot be improved by the heuristic.

    assert selected is not None  # At least one complete iteration always runs.
    reason = "block" if len(threats) == 1 else "best"
    if variety and not threats and abs(selected.score) < WIN_SCORE - depth:
        safe = sorted((candidate for candidate in best_choices
                       if candidate.bound == "exact"
                       and candidate.score > -WIN_SCORE + depth
                       and selected.score - candidate.score <= EASY_SCORE_TOLERANCE),
                      key=lambda candidate: candidate.score, reverse=True)[:EASY_CANDIDATE_COUNT]
        alternatives = [candidate for candidate in safe if candidate.column != selected.column]
        random = rng if rng is not None else Random()
        if alternatives and random.random() < EASY_MISTAKE_CHANCE:
            selected = random.choice(alternatives)
            reason = "easy"
    # A timed-out partial iteration is never presented as the final decision.
    current_depth, current_column = completed_depth, None
    candidates = list(best_choices)
    publish(force=True)
    return result(selected.column, selected.score, best_choices, reason)
