"""Self-contained depth-limited Minimax with Alpha-Beta pruning."""

from dataclasses import dataclass
from math import inf
from threading import Event
from time import perf_counter

from .constants import (
    AI, AI_THREE_WEIGHT, AI_TWO_WEIGHT, CENTER_COLUMN, CENTER_WEIGHT,
    COLUMNS, CONNECT, DRAW_SCORE, EMPTY, FOUR_WEIGHT, HUMAN,
    HUMAN_THREE_WEIGHT, HUMAN_TWO_WEIGHT, MOVE_ORDER, ROWS, WIN_SCORE,
)
from .game import Board, WINDOWS


@dataclass(frozen=True)
class SearchStats:
    depth: int
    nodes: int
    cutoffs: int
    elapsed_ms: float
    score: int


@dataclass(frozen=True)
class SearchResult:
    column: int | None
    stats: SearchStats


class SearchCancelled(Exception):
    """Cooperative cancellation on restart, settings change, or exit."""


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


def choose_move(board: Board, depth: int, cancel: Event | None = None) -> SearchResult:
    """Choose an AI move without modifying the caller's board.

    MAX is AI, MIN is human. A faster win has a larger score; a later
    unavoidable loss is preferred. Alpha/Beta are bounds, not heuristics.
    A single private copy is changed and restored for every search branch.
    """
    if depth < 1:
        raise ValueError("Search depth must be positive")
    started = perf_counter()
    nodes = 0
    cutoffs = 0
    cells = [list(row) for row in board.cells]
    next_rows = [sum(board.cells[r][c] == EMPTY for r in range(ROWS)) - 1
                 for c in range(COLUMNS)]

    def check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise SearchCancelled()

    def result(column: int | None, score: int) -> SearchResult:
        return SearchResult(column, SearchStats(
            depth, nodes, cutoffs, (perf_counter() - started) * 1000, score))

    def minimax(remaining: int, player: int, alpha: float, beta: float,
                ply: int, last: tuple[int, int, int] | None) -> tuple[int, int | None]:
        nonlocal nodes, cutoffs
        check_cancel()
        nodes += 1
        if last is not None and _wins_at(cells, *last):
            return (WIN_SCORE - ply if last[2] == AI else -WIN_SCORE + ply), None
        moves = [col for col in MOVE_ORDER if next_rows[col] >= 0]
        if not moves:
            return DRAW_SCORE, None
        if remaining == 0:
            return _evaluate(cells), None

        maximizing = player == AI
        best_score = -inf if maximizing else inf
        best_column = moves[0]
        for col in moves:
            row = next_rows[col]
            cells[row][col] = player
            next_rows[col] -= 1
            try:
                score, _ = minimax(remaining - 1, HUMAN if maximizing else AI,
                                   alpha, beta, ply + 1, (row, col, player))
            finally:
                cells[row][col] = EMPTY
                next_rows[col] += 1
            if (maximizing and score > best_score) or (not maximizing and score < best_score):
                best_score, best_column = score, col
            if maximizing:
                alpha = max(alpha, best_score)
            else:
                beta = min(beta, best_score)
            if alpha >= beta:
                cutoffs += 1
                break
        return int(best_score), best_column

    check_cancel()
    winner = board.winner
    if winner is not None or board.is_draw:
        nodes = 1
        return result(None, WIN_SCORE if winner == AI else -WIN_SCORE if winner == HUMAN else DRAW_SCORE)

    # Protect even depth-one callers from an obvious threat. At normal depths
    # Minimax itself also sees the opponent's immediate winning reply.
    if depth == 1:
        threats = []
        for col in board.legal_moves():
            check_cancel()
            nodes += 1
            if board.drop(col, AI).winner == AI:
                return result(col, WIN_SCORE - 1)
            if board.drop(col, HUMAN).winner == HUMAN:
                threats.append(col)
        if len(threats) == 1:
            return result(threats[0], evaluate(board.drop(threats[0], AI)))

    score, column = minimax(depth, AI, -inf, inf, 0, None)
    return result(column, score)
