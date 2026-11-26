"""Main-thread game control and a single, cancellable background search."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging
from queue import Empty, Full, Queue
from threading import Event
from typing import Callable

from .ai import Candidate, SearchCancelled, SearchProgress, SearchResult, SearchStats, choose_move
from .constants import (
    AI, ANALYSIS_FINAL_DURATION, ANALYSIS_STEP_DURATION, DEFAULT_DIFFICULTY,
    DIFFICULTIES, HARD_TIME_LIMIT, HUMAN,
)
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
    updates: Queue[SearchProgress]


class GameSession:
    """Workers only read snapshots; all state changes happen in the UI thread.

    Cancelled tasks remain tracked until done. This prevents a second search
    from starting while the previous one is still stopping. Both the game ID
    and immutable board snapshot must match before accepting a result.
    """

    def __init__(self, search: Search | None = None) -> None:
        self.game = Game()
        self.game_id = 0
        self.difficulty = DEFAULT_DIFFICULTY
        self.first_player = HUMAN
        self.active = False
        self.closed = False
        self.falling: FallingToken | None = None
        self.stats: SearchStats | None = None
        self.error: str | None = None
        self.show_analysis = False
        self.analysis: SearchResult | None = None
        self.analysis_board: Board | None = None
        self.progress: SearchProgress | None = None
        self.replaying = False
        self.replay_paused = False
        self.replay_index = 0
        self.replay_time = 0.0
        self._search = search
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="connect-four-ai")
        self._task: SearchTask | None = None

    def _invalidate(self) -> None:
        self.game_id += 1
        self.falling = None
        self._clear_analysis()
        if self._task is not None:
            self._task.cancel.set()
            self._task.future.cancel()

    def _clear_analysis(self) -> None:
        self.analysis = None
        self.analysis_board = None
        self.progress = None
        self.replaying = False
        self.replay_paused = False
        self.replay_index = 0
        self.replay_time = 0.0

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
        if self.replaying:
            return "Показ аналізу ШІ..."
        return "Ваш хід" if self.game.turn == HUMAN else "ШІ думає..."

    def _prepare_drop(self, column: int) -> None:
        self.falling = FallingToken(self.game_id, self.game.board,
                                    self.game.board.landing_row(column), column,
                                    self.game.turn)

    def human_move(self, column: int) -> bool:
        if not self.can_human_play or column not in self.game.board.legal_moves():
            return False
        self._clear_analysis()
        self._prepare_drop(column)
        return True

    @property
    def replay_candidate(self) -> Candidate | None:
        if self.analysis is None:
            return None
        choices = self.analysis.candidates
        if self.replaying and self.replay_index < len(choices):
            return choices[self.replay_index]
        return next((choice for choice in choices
                     if choice.column == self.analysis.column), None)

    def skip_analysis(self) -> None:
        if (self.replaying and self.analysis is not None
                and self.analysis_board == self.game.board and self.active
                and self.game.turn == AI and self.analysis.column in self.game.board.legal_moves()):
            self.replaying = False
            self.replay_paused = False
            self._prepare_drop(self.analysis.column)

    def advance_analysis(self, elapsed: float) -> None:
        if not self.replaying or self.replay_paused or self.analysis is None:
            return
        self.replay_time += max(0, elapsed)
        while self.replaying:
            duration = (ANALYSIS_STEP_DURATION if self.replay_index < len(self.analysis.candidates)
                        else ANALYSIS_FINAL_DURATION)
            if self.replay_time < duration:
                break
            self.replay_time -= duration
            self.replay_index += 1
            if self.replay_index > len(self.analysis.candidates):
                self.skip_analysis()

    def inspect_candidate(self, column: int) -> None:
        if self.replaying and self.analysis is not None:
            for index, candidate in enumerate(self.analysis.candidates):
                if candidate.column == column:
                    self.replay_index = index
                    self.replay_time = 0.0
                    self.replay_paused = True
                    break

    def _run_search(self, board: Board, depth: int, cancel: Event,
                    difficulty: str, updates: Queue[SearchProgress]) -> SearchResult:
        if self._search is not None:
            return self._search(board, depth, cancel)

        def publish(update: SearchProgress) -> None:
            # A bounded mailbox keeps only the latest immutable snapshot.
            # The worker never mutates UI/session state or waits for a frame.
            try:
                updates.put_nowait(update)
            except Full:
                try:
                    updates.get_nowait()
                except Empty:
                    pass
                updates.put_nowait(update)

        hard = difficulty == "Складний"
        return choose_move(board, depth, cancel, variety=difficulty == "Легкий",
                           iterative=hard, time_limit=HARD_TIME_LIMIT if hard else None,
                           progress=publish)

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
        if self._task is not None:
            task = self._task
            try:
                update = task.updates.get_nowait()
            except Empty:
                pass
            else:
                if (not task.cancel.is_set() and task.game_id == self.game_id
                        and task.board == self.game.board and self.active):
                    self.progress = update
                    self.analysis_board = task.board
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
                            self.analysis = result
                            self.analysis_board = task.board
                            self.progress = None
                            if self.show_analysis and result.candidates:
                                self.replaying = True
                                self.replay_paused = False
                                self.replay_index = 0
                                self.replay_time = 0.0
                            else:
                                self._prepare_drop(result.column)
        if (self.active and self._task is None and self.falling is None
                and not self.replaying
                and self.game.turn == AI and not self.game.board.is_terminal
                and self.error is None):
            snapshot, cancel = self.game.board, Event()
            updates: Queue[SearchProgress] = Queue(maxsize=1)
            self.progress = None
            self.analysis_board = snapshot
            future = self._executor.submit(self._run_search, snapshot,
                                           DIFFICULTIES[self.difficulty], cancel,
                                           self.difficulty, updates)
            self._task = SearchTask(self.game_id, snapshot, cancel, future, updates)

    def close(self) -> None:
        if not self.closed:
            self._invalidate()
            self.closed = True
            self.active = False
            self._executor.shutdown(wait=True, cancel_futures=True)
