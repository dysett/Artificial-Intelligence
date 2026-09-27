import pytest

from src.game import Board


@pytest.fixture
def draw_board() -> Board:
    return Board(tuple(
        (1, 1, 2, 2, 1, 1, 2) if row % 2 == 0 else (2, 2, 1, 1, 2, 2, 1)
        for row in range(6)))
