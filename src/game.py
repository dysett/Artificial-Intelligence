"""Connect Four rules. Row zero is the top; snapshots are immutable."""

from dataclasses import dataclass, field
from typing import Iterator

from .constants import AI, COLUMNS, CONNECT, EMPTY, HUMAN, MOVE_ORDER, ROWS

Cell = tuple[int, int]
Grid = tuple[tuple[int, ...], ...]


def _windows() -> tuple[tuple[Cell, ...], ...]:
    windows = []
    for row in range(ROWS):
        for col in range(COLUMNS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_row = row + (CONNECT - 1) * dr
                end_col = col + (CONNECT - 1) * dc
                if 0 <= end_row < ROWS and 0 <= end_col < COLUMNS:
                    windows.append(tuple((row + i * dr, col + i * dc)
                                         for i in range(CONNECT)))
    return tuple(windows)


WINDOWS = _windows()


@dataclass(frozen=True)
class Board:
    """A value object: dropping a token creates a new board."""

    cells: Grid = field(default_factory=lambda: tuple(
        (EMPTY,) * COLUMNS for _ in range(ROWS)))

    def __post_init__(self) -> None:
        # Accept sequences for fixtures, but never retain mutable caller data.
        cells = tuple(tuple(row) for row in self.cells)
        if len(cells) != ROWS or any(len(row) != COLUMNS for row in cells):
            raise ValueError("Board must contain 6 rows of 7 cells")
        if any(cell not in (EMPTY, HUMAN, AI) for row in cells for cell in row):
            raise ValueError("Unknown token")
        for col in range(COLUMNS):
            occupied = False
            for row in range(ROWS):
                if cells[row][col] != EMPTY:
                    occupied = True
                elif occupied:
                    raise ValueError("Tokens cannot float above empty cells")
        object.__setattr__(self, "cells", cells)

    def legal_moves(self) -> list[int]:
        return [col for col in MOVE_ORDER if self.cells[0][col] == EMPTY]

    def landing_row(self, column: int) -> int:
        if not 0 <= column < COLUMNS:
            raise ValueError("Column outside the board")
        for row in range(ROWS - 1, -1, -1):
            if self.cells[row][column] == EMPTY:
                return row
        raise ValueError("Column is full")

    def drop(self, column: int, player: int) -> "Board":
        if player not in (HUMAN, AI):
            raise ValueError("Unknown player")
        row = self.landing_row(column)
        cells = list(self.cells)
        cells[row] = cells[row][:column] + (player,) + cells[row][column + 1:]
        return Board(tuple(cells))

    def winning_cells(self, player: int) -> tuple[Cell, ...]:
        if player not in (HUMAN, AI):
            raise ValueError("Unknown player")
        for window in WINDOWS:
            if all(self.cells[row][col] == player for row, col in window):
                return window
        return ()

    @property
    def winner(self) -> int | None:
        for player in (HUMAN, AI):
            if self.winning_cells(player):
                return player
        return None

    @property
    def is_draw(self) -> bool:
        return not self.legal_moves() and self.winner is None

    @property
    def is_terminal(self) -> bool:
        return self.winner is not None or not self.legal_moves()

    def windows(self) -> Iterator[tuple[int, ...]]:
        for window in WINDOWS:
            yield tuple(self.cells[row][col] for row, col in window)


@dataclass
class Game:
    """Turn order and terminal-state enforcement around immutable boards."""

    board: Board = field(default_factory=Board)
    turn: int = HUMAN

    def __post_init__(self) -> None:
        if self.turn not in (HUMAN, AI):
            raise ValueError("Unknown first player")

    def play(self, column: int) -> Cell:
        if self.board.is_terminal:
            raise ValueError("Game has ended")
        row = self.board.landing_row(column)
        self.board = self.board.drop(column, self.turn)
        if not self.board.is_terminal:
            self.turn = AI if self.turn == HUMAN else HUMAN
        return row, column
