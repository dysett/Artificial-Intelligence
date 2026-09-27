from threading import Event

import pytest

from src.ai import SearchCancelled, choose_move, evaluate, evaluate_window
from src.constants import (
    AI, AI_THREE_WEIGHT, AI_TWO_WEIGHT, CENTER_WEIGHT, DIFFICULTIES,
    FOUR_WEIGHT, HUMAN, HUMAN_THREE_WEIGHT, HUMAN_TWO_WEIGHT, WIN_SCORE,
)
from src.game import Board


@pytest.mark.parametrize("depth", [1, *DIFFICULTIES.values()])
@pytest.mark.parametrize("vertical", [False, True])
def test_ai_takes_immediate_win(depth: int, vertical: bool) -> None:
    board = Board()
    for col in ([0] * 3 if vertical else [0, 1, 2]):
        board = board.drop(col, AI)
    result = choose_move(board, depth)
    assert result.column == (0 if vertical else 3)
    assert result.stats.score == WIN_SCORE - 1


@pytest.mark.parametrize("depth", [1, *DIFFICULTIES.values()])
@pytest.mark.parametrize("vertical", [False, True])
def test_ai_blocks_immediate_human_win(depth: int, vertical: bool) -> None:
    board = Board()
    for col in ([6] * 3 if vertical else [0, 1, 2]):
        board = board.drop(col, HUMAN)
    result = choose_move(board, depth)
    assert result.column == (6 if vertical else 3)


@pytest.mark.parametrize("depth", DIFFICULTIES.values())
def test_own_win_has_priority_over_block(depth: int) -> None:
    board = Board()
    for _ in range(3):
        board = board.drop(0, HUMAN).drop(6, AI)
    assert choose_move(board, depth).column == 6


def test_ai_never_uses_full_column() -> None:
    board = Board()
    for player in (HUMAN, AI) * 3:
        board = board.drop(3, player)
    result = choose_move(board, 4)
    assert result.column in board.legal_moves()
    assert result.column != 3


def test_minimax_does_not_modify_caller() -> None:
    board = Board().drop(3, HUMAN).drop(2, AI).drop(3, HUMAN)
    snapshot = board.cells
    result = choose_move(board, 4)
    assert board.cells is snapshot
    assert board.cells == snapshot
    assert result.stats.nodes > 1
    assert result.stats.cutoffs > 0
    assert result.stats.depth == 4
    assert result.stats.elapsed_ms >= 0


def test_center_preference_and_determinism() -> None:
    first, second = choose_move(Board(), 2), choose_move(Board(), 2)
    assert first.column == second.column == 3
    assert first.stats.score == second.stats.score
    assert first.stats.nodes == second.stats.nodes


@pytest.mark.parametrize("player", [HUMAN, AI])
def test_terminal_win_has_no_move(player: int) -> None:
    board = Board()
    for col in range(4):
        board = board.drop(col, player)
    result = choose_move(board, 4)
    assert result.column is None
    assert result.stats.score == (WIN_SCORE if player == AI else -WIN_SCORE)


def test_terminal_draw_has_no_move(draw_board: Board) -> None:
    result = choose_move(draw_board, 6)
    assert result.column is None
    assert result.stats.score == 0


def test_only_legal_move_on_last_cell(draw_board: Board) -> None:
    cells = [list(row) for row in draw_board.cells]
    cells[0][0] = 0
    assert choose_move(Board(cells), 4).column == 0


@pytest.mark.parametrize(("window", "expected"), [
    ((AI, AI, AI, AI), FOUR_WEIGHT),
    ((AI, AI, AI, 0), AI_THREE_WEIGHT),
    ((AI, AI, 0, 0), AI_TWO_WEIGHT),
    ((HUMAN, HUMAN, HUMAN, 0), -HUMAN_THREE_WEIGHT),
    ((HUMAN, HUMAN, 0, 0), -HUMAN_TWO_WEIGHT),
    ((HUMAN, HUMAN, HUMAN, HUMAN), -FOUR_WEIGHT),
    ((HUMAN, AI, AI, 0), 0),
])
def test_explainable_heuristic_weights(window: tuple[int, ...], expected: int) -> None:
    assert evaluate_window(window) == expected


def test_center_bonus_and_terminal_dominates_heuristic() -> None:
    assert evaluate(Board().drop(3, AI)) == CENTER_WEIGHT
    assert WIN_SCORE > 69 * FOUR_WEIGHT + 6 * CENTER_WEIGHT


def test_cancellation_and_invalid_depth() -> None:
    cancellation = Event()
    cancellation.set()
    with pytest.raises(SearchCancelled):
        choose_move(Board(), 6, cancellation)
    with pytest.raises(ValueError):
        choose_move(Board(), 0)


def _unpruned(board: Board, depth: int, turn: int, ply: int = 0) -> tuple[int, int]:
    """Independent small-tree oracle: full expansion, no Alpha/Beta."""
    winner = board.winner
    if winner is not None:
        return (WIN_SCORE - ply if winner == AI else -WIN_SCORE + ply), 1
    if board.is_draw:
        return 0, 1
    if depth == 0:
        return evaluate(board), 1
    nodes = 1
    scores = []
    for col in board.legal_moves():
        score, child_nodes = _unpruned(board.drop(col, turn), depth - 1,
                                       HUMAN if turn == AI else AI, ply + 1)
        nodes += child_nodes
        scores.append(score)
    return (max(scores) if turn == AI else min(scores)), nodes


def test_alpha_beta_matches_full_minimax_and_visits_fewer_nodes() -> None:
    board = Board().drop(3, HUMAN).drop(2, AI).drop(4, HUMAN)
    reference_score, reference_nodes = _unpruned(board, 3, AI)
    result = choose_move(board, 3)
    assert result.stats.score == reference_score
    assert result.stats.nodes < reference_nodes
    assert result.stats.cutoffs > 0


def test_depth_changes_decision_on_a_strategic_position() -> None:
    # Human starts; AI to move. Depth 4 sees a forced win on its second turn.
    board = Board()
    for index, col in enumerate((0, 6, 3, 1, 2, 2, 0, 4, 2, 4, 0, 0, 5)):
        board = board.drop(col, HUMAN if index % 2 == 0 else AI)
    easy, medium, hard = (choose_move(board, depth) for depth in (2, 4, 6))
    assert easy.column == 4
    assert medium.column == hard.column == 3
    assert medium.stats.score == hard.stats.score == WIN_SCORE - 3
    assert hard.stats.nodes > easy.stats.nodes


@pytest.mark.parametrize("direction", ["slash", "backslash"])
def test_ai_completes_diagonal_win(direction: str) -> None:
    positions = ([(5 - col, col) for col in range(4)] if direction == "slash"
                 else [(2 + col, col) for col in range(4)])
    cells = [[0] * 7 for _ in range(6)]
    for index, (row, col) in enumerate(positions):
        for below in range(row + 1, 6):
            cells[below][col] = HUMAN
        if index < 3:
            cells[row][col] = AI
    board = Board(cells)
    assert board.winner is None
    result = choose_move(board, 4)
    assert result.column == 3
    assert board.drop(result.column, AI).winner == AI
