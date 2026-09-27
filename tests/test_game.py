import pytest

from src.constants import AI, COLUMNS, EMPTY, HUMAN, MOVE_ORDER, ROWS
from src.game import Board, Game, WINDOWS


def test_new_board_empty() -> None:
    board = Board()
    assert len(board.cells) == ROWS
    assert all(len(row) == COLUMNS and all(cell == EMPTY for cell in row) for row in board.cells)
    assert board.winner is None
    assert not board.is_draw


def test_drop_bottom_and_independent_boards() -> None:
    original = Board()
    after = original.drop(3, HUMAN)
    assert after.cells[5][3] == HUMAN
    assert original == Board()


def test_stacking_and_turn_order() -> None:
    game = Game()
    assert game.play(2) == (5, 2)
    assert game.turn == AI
    assert game.play(2) == (4, 2)
    assert game.turn == HUMAN
    assert game.board.cells[5][2] == HUMAN
    assert game.board.cells[4][2] == AI


def test_full_column_rejected_without_changing_turn_or_board() -> None:
    game = Game()
    for _ in range(ROWS):
        game.play(0)
    original, turn = game.board, game.turn
    with pytest.raises(ValueError, match="full"):
        game.play(0)
    assert game.board is original
    assert game.turn == turn


@pytest.mark.parametrize("player", [HUMAN, AI])
@pytest.mark.parametrize("direction", ["horizontal", "vertical", "slash", "backslash"])
def test_all_win_directions(player: int, direction: str) -> None:
    positions = {
        "horizontal": [(5, c) for c in range(4)],
        "vertical": [(r, 0) for r in range(2, 6)],
        "slash": [(5 - c, c) for c in range(4)],
        "backslash": [(2 + c, c) for c in range(4)],
    }[direction]
    cells = [[EMPTY] * COLUMNS for _ in range(ROWS)]
    for row, col in positions:
        cells[row][col] = player
        for below in range(row + 1, ROWS):
            if cells[below][col] == EMPTY:
                cells[below][col] = AI if player == HUMAN else HUMAN
    board = Board(cells)
    assert board.winner == player
    assert set(board.winning_cells(player)) == set(positions)
    assert board.is_terminal


def test_draw(draw_board: Board) -> None:
    assert draw_board.winner is None
    assert draw_board.is_draw
    assert draw_board.is_terminal
    assert draw_board.legal_moves() == []


def test_full_winning_board_is_not_draw(draw_board: Board) -> None:
    cells = [list(row) for row in draw_board.cells]
    cells[0] = [HUMAN] * COLUMNS
    board = Board(cells)
    assert board.winner == HUMAN
    assert not board.is_draw


@pytest.mark.parametrize("terminal", ["win", "draw"])
def test_moves_blocked_after_game_over(terminal: str, draw_board: Board) -> None:
    board = draw_board if terminal == "draw" else Board()
    if terminal == "win":
        for column in range(4):
            board = board.drop(column, HUMAN)
    game = Game(board)
    original = game.board
    with pytest.raises(ValueError, match="ended"):
        game.play(6)
    assert game.board is original


def test_legal_moves_and_center_order() -> None:
    board = Board()
    assert board.legal_moves() == list(MOVE_ORDER)
    for token in (HUMAN, AI) * 3:
        board = board.drop(3, token)
    assert board.legal_moves() == [2, 4, 1, 5, 0, 6]


@pytest.mark.parametrize("column", [-1, 7, 100])
def test_invalid_column(column: int) -> None:
    with pytest.raises(ValueError):
        Board().drop(column, HUMAN)


def test_immutable_snapshot_of_caller_data() -> None:
    cells = [[EMPTY] * COLUMNS for _ in range(ROWS)]
    board = Board(cells)
    cells[5][0] = AI
    assert board == Board()


def test_invalid_shape_token_and_gravity() -> None:
    with pytest.raises(ValueError, match="6 rows"):
        Board(((0,),))
    cells = [[EMPTY] * COLUMNS for _ in range(ROWS)]
    cells[5][0] = 3
    with pytest.raises(ValueError, match="Unknown"):
        Board(cells)
    cells[5][0], cells[4][0] = EMPTY, AI
    with pytest.raises(ValueError, match="float"):
        Board(cells)
    with pytest.raises(ValueError, match="player"):
        Board().drop(0, EMPTY)


def test_exactly_69_distinct_four_cell_windows() -> None:
    assert len(WINDOWS) == len(set(WINDOWS)) == 69
    assert all(len(window) == 4 for window in WINDOWS)
