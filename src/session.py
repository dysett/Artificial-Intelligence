"""Main-thread game control and a single, cancellable background search."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging
from threading import Event
from typing import Callable

from .ai import SearchCancelled, SearchResult, SearchStats, choose_move
from .constants import AI, DEFAULT_DIFFICULTY, DIFFICULTIES, HUMAN
from .game import Board, Game

Search = Callable[[Board, int, Event], SearchResult]


@dataclass(frozen=True)
class FallingToken:
    game_id: int
    board: Board
    row: int
    column: int
    player: int


@dataclass(frozen=True)
class SearchTask:
    game_id: int
    board: Board
    cancel: Event
    future: Future[SearchResult]


class GameSession:
    """Workers only read snapshots; all state changes happen in the UI thread.

    Cancelled tasks remain tracked until done. This prevents a second search
    from starting while the previous one is still stopping. Both the game ID
    and immutable board snapshot must match before accepting a result.
    """

    def __init__(self, search: Search = choose_move) -> None:
        self.game = Game()
        self.game_id = 0
        self.difficulty = DEFAULT_DIFFICULTY
        self.first_player = HUMAN
        self.active = False
        self.closed = False
        self.falling: FallingToken | None = None
        self.stats: SearchStats | None = None
        self.error: str | None = None
        self._search = search
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="connect-four-ai")
        self._task: SearchTask | None = None

    def _invalidate(self) -> None:
        self.game_id += 1
        self.falling = None
        if self._task is not None:
            self._task.cancel.set()
            self._task.future.cancel()

    def new_game(self, difficulty: str | None = None, first_player: int | None = None) -> None:
        if self.closed:
            raise RuntimeError("Session is closed")
        difficulty = self.difficulty if difficulty is None else difficulty
        first_player = self.first_player if first_player is None else first_player
        if difficulty not in DIFFICULTIES or first_player not in (HUMAN, AI):
            raise ValueError("Invalid game settings")
        self._invalidate()
        self.difficulty, self.first_player = difficulty, first_player
        self.game = Game(turn=first_player)
        self.stats = None
        self.error = None
        self.active = True

    def show_settings(self) -> None:
        self._invalidate()
        self.active = False

    @property
    def can_human_play(self) -> bool:
        return (self.active and not self.closed and not self.error
                and self.falling is None and self.game.turn == HUMAN
                and not self.game.board.is_terminal)

    @property
    def status(self) -> str:
        if self.error:
            return self.error
        if self.game.board.winner == HUMAN:
            return "Ви перемогли"
        if self.game.board.winner == AI:
            return "Переміг ШІ"
        if self.game.board.is_draw:
            return "Нічия"
        if self.falling is not None:
            return "Фішка падає..."
        return "Ваш хід" if self.game.turn == HUMAN else "ШІ думає..."

    def _prepare_drop(self, column: int) -> None:
        self.falling = FallingToken(self.game_id, self.game.board,
                                    self.game.board.landing_row(column), column,
                                    self.game.turn)

    def human_move(self, column: int) -> bool:
        if not self.can_human_play or column not in self.game.board.legal_moves():
            return False
        self._prepare_drop(column)
        return True

    def finish_animation(self, token: FallingToken) -> bool:
        if (token is not self.falling or token.game_id != self.game_id
                or token.board != self.game.board or not self.active or self.closed):
            return False
        self.game.play(token.column)
        self.falling = None
        return True

    def poll(self) -> None:
        """Nonblocking: consume one result, then start a search if needed."""
        if self.closed:
            return
        if self._task is not None and self._task.future.done():
            task, self._task = self._task, None
            current = (not task.cancel.is_set() and task.game_id == self.game_id
                       and task.board == self.game.board and self.active
                       and self.game.turn == AI and self.falling is None
                       and not self.game.board.is_terminal)
            if not task.future.cancelled():
                try:
                    result = task.future.result()
                except SearchCancelled:
                    pass  # Expected cooperative cancellation, never a game move.
                except Exception:
                    logging.exception("AI worker failed")
                    if current:
                        self.error = "Помилка ШІ. Почніть нову гру."
                else:
                    if current:
                        if result.column not in self.game.board.legal_moves():
                            self.error = "Недопустимий хід ШІ. Почніть нову гру."
                        else:
                            self.stats = result.stats
                            self._prepare_drop(result.column)
        if (self.active and self._task is None and self.falling is None
                and self.game.turn == AI and not self.game.board.is_terminal
                and self.error is None):
            snapshot, cancel = self.game.board, Event()
            future = self._executor.submit(self._search, snapshot,
                                           DIFFICULTIES[self.difficulty], cancel)
            self._task = SearchTask(self.game_id, snapshot, cancel, future)

    def close(self) -> None:
        if not self.closed:
            self._invalidate()
            self.closed = True
            self.active = False
            self._executor.shutdown(wait=True, cancel_futures=True)
