from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep

import pytest

from src.ai import SearchCancelled, SearchProgress, SearchResult, SearchStats, choose_move
from src.constants import AI, DIFFICULTIES, HUMAN
from src.game import Board, Game
from src.session import GameSession


def wait_for_drop(session: GameSession) -> None:
    deadline = monotonic() + 5
    while session.falling is None and monotonic() < deadline:
        session.poll()
        sleep(0.001)
    assert session.falling is not None, session.error


def fake_result(column: int, depth: int) -> SearchResult:
    return SearchResult(column, SearchStats(depth, 1, 0, 0.1, 0))


def test_animation_commits_exactly_once_and_blocks_input() -> None:
    session = GameSession()
    try:
        session.new_game()
        assert session.human_move(3)
        token = session.falling
        assert token is not None
        assert session.game.board == Board()
        assert not session.human_move(4)
        assert session.finish_animation(token)
        assert not session.finish_animation(token)
        assert session.game.board.cells[5][3] == HUMAN
        assert session.game.turn == AI
        assert not session.human_move(4)
    finally:
        session.close()


def test_old_animation_does_not_modify_new_game() -> None:
    session = GameSession()
    try:
        session.new_game()
        session.human_move(2)
        token = session.falling
        session.new_game()
        assert token is not None
        assert not session.finish_animation(token)
        assert session.game.board == Board()
    finally:
        session.close()


@pytest.mark.parametrize("destination", ["restart", "settings"])
def test_stale_running_result_is_rejected_and_searches_do_not_overlap(destination: str) -> None:
    entered, release = Event(), Event()
    calls = []

    def slow_search(board: Board, depth: int, cancel: Event) -> SearchResult:
        calls.append(board)
        entered.set()
        assert release.wait(3)
        # Deliberately ignores cancellation: even this result must be rejected.
        return fake_result(6, depth)

    session = GameSession(slow_search)
    try:
        session.new_game(first_player=AI)
        session.poll()
        assert entered.wait(2)
        assert not session.human_move(0)
        if destination == "restart":
            session.new_game(first_player=HUMAN)
            session.human_move(3)
            token = session.falling
            assert token is not None
            session.finish_animation(token)
        else:
            session.show_settings()
        new_snapshot = session.game.board
        for _ in range(10):
            session.poll()
        assert len(calls) == 1
        old_task = session._task
        assert old_task is not None and old_task.cancel.is_set()
        release.set()
        old_task.future.result(timeout=2)
        session.poll()
        assert session.game.board == new_snapshot
        assert session.falling is None
        assert session.stats is None
        if destination == "restart":
            wait_for_drop(session)
            assert len(calls) == 2
        else:
            assert not session.active
            assert len(calls) == 1
    finally:
        release.set()
        session.close()


def test_result_for_different_board_version_is_rejected() -> None:
    entered, release = Event(), Event()

    def slow_search(board: Board, depth: int, cancel: Event) -> SearchResult:
        entered.set()
        assert release.wait(3)
        return fake_result(6, depth)

    session = GameSession(slow_search)
    try:
        session.new_game(first_player=AI)
        session.poll()
        assert entered.wait(2)
        session.game = Game(Board().drop(0, AI), HUMAN)
        task = session._task
        assert task is not None
        release.set()
        task.future.result(timeout=2)
        session.poll()
        assert session.falling is None
        assert session.stats is None
        assert session.game.board.cells[5][6] == 0
    finally:
        release.set()
        session.close()


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_ai_first_and_difficulty_passed_to_worker(difficulty: str) -> None:
    depths = []

    def search(board: Board, depth: int, cancel: Event) -> SearchResult:
        depths.append(depth)
        return choose_move(board, 2, cancel)

    session = GameSession(search)
    try:
        session.new_game(difficulty, AI)
        assert session.status == "ШІ думає..."
        wait_for_drop(session)
        assert depths == [DIFFICULTIES[difficulty]]
        token = session.falling
        assert token is not None and token.player == AI
        session.finish_animation(token)
        assert session.game.turn == HUMAN
        assert session.can_human_play
    finally:
        session.close()


@pytest.mark.parametrize("winner", [HUMAN, AI])
def test_terminal_status_and_no_more_moves(winner: int) -> None:
    board = Board()
    for col in (0, 1, 2):
        board = board.drop(col, winner)
    session = GameSession()
    try:
        session.new_game()
        session.game = Game(board, winner)
        if winner == HUMAN:
            assert session.human_move(3)
        else:
            wait_for_drop(session)
        token = session.falling
        assert token is not None
        session.finish_animation(token)
        assert session.status == ("Ви перемогли" if winner == HUMAN else "Переміг ШІ")
        assert not session.human_move(4)
        session.poll()
        assert session.falling is None and session._task is None
    finally:
        session.close()


def test_draw_commits_and_blocks_moves(draw_board: Board) -> None:
    cells = [list(row) for row in draw_board.cells]
    cells[0][0] = 0
    session = GameSession()
    try:
        session.new_game()
        session.game = Game(Board(cells), HUMAN)
        assert session.human_move(0)
        token = session.falling
        assert token is not None
        session.finish_animation(token)
        assert session.status == "Нічия"
        assert not session.human_move(1)
        session.poll()
        assert session._task is None
    finally:
        session.close()


def test_closing_cancels_worker_and_joins_thread() -> None:
    entered, stopped = Event(), Event()

    def search(board: Board, depth: int, cancel: Event) -> SearchResult:
        entered.set()
        assert cancel.wait(3)
        stopped.set()
        raise SearchCancelled()

    session = GameSession(search)
    session.new_game(first_player=AI)
    session.poll()
    assert entered.wait(2)
    session.close()
    session.close()
    assert stopped.is_set()
    assert session.closed
    assert all(not thread.is_alive() for thread in session._executor._threads)


def test_running_minimax_observes_cancellation() -> None:
    cancel, entered = Event(), Event()

    def search() -> SearchResult:
        entered.set()
        return choose_move(Board(), 12, cancel)

    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(search)
        assert entered.wait(2)
        sleep(0.02)
        cancel.set()
        with pytest.raises(SearchCancelled):
            future.result(timeout=2)


def test_worker_failure_is_visible_and_can_be_restarted(caplog: pytest.LogCaptureFixture) -> None:
    def failing_search(board: Board, depth: int, cancel: Event) -> SearchResult:
        raise RuntimeError("test failure")

    session = GameSession(failing_search)
    try:
        session.new_game(first_player=AI)
        session.poll()
        task = session._task
        assert task is not None
        with pytest.raises(RuntimeError):
            task.future.result(timeout=2)
        session.poll()
        assert session.error is not None
        assert "AI worker failed" in caplog.text
        assert session._task is None
        session.new_game(first_player=HUMAN)
        assert session.error is None
        assert session.can_human_play
    finally:
        session.close()


def wait_for_replay(session: GameSession) -> None:
    deadline = monotonic() + 3
    while not session.replaying and monotonic() < deadline:
        session.poll()
        sleep(0.001)
    assert session.replaying, session.error


def test_analysis_replay_blocks_moves_pauses_and_commits_only_once() -> None:
    calls = []

    def search(board, depth, cancel):
        calls.append(board)
        return choose_move(board, 2, cancel)

    session = GameSession(search)
    try:
        session.show_analysis = True
        session.new_game(first_player=AI)
        wait_for_replay(session)
        assert session.status == "Показ аналізу ШІ..."
        assert session.game.board == Board()
        assert not session.human_move(0)
        for _ in range(5):
            session.poll()
        assert len(calls) == 1
        session.inspect_candidate(0)
        assert session.replay_paused
        assert session.replay_candidate.column == 0
        session.advance_analysis(100)
        assert session.game.board == Board()
        assert session.falling is None
        session.skip_analysis()
        token = session.falling
        assert token is not None
        session.skip_analysis()
        assert session.falling is token
        assert session.finish_animation(token)
        assert not session.finish_animation(token)
        assert session.game.turn == HUMAN
    finally:
        session.close()


@pytest.mark.parametrize("destination", ["restart", "settings"])
def test_reset_during_replay_discards_every_visual_state(destination: str) -> None:
    session = GameSession(lambda board, depth, cancel: choose_move(board, 2, cancel))
    try:
        session.show_analysis = True
        session.new_game(first_player=AI)
        wait_for_replay(session)
        if destination == "restart":
            session.new_game(first_player=HUMAN)
        else:
            session.show_settings()
        session.advance_analysis(100)
        session.poll()
        assert session.game.board == Board()
        assert not session.replaying
        assert session.analysis is None
        assert session.analysis_board is None
        assert session.progress is None
        assert session.falling is None
    finally:
        session.close()


def test_auto_replay_finishes_and_next_human_move_clears_preview() -> None:
    session = GameSession(lambda board, depth, cancel: choose_move(board, 2, cancel))
    try:
        session.show_analysis = True
        session.new_game(first_player=AI)
        wait_for_replay(session)
        session.advance_analysis(100)
        assert not session.replaying
        assert session.falling is not None
        session.finish_animation(session.falling)
        assert session.analysis is not None
        assert session.human_move(1)
        assert session.analysis is None
        assert session.analysis_board is None
    finally:
        session.close()


def test_old_progress_cannot_reappear_after_restart() -> None:
    entered, release = Event(), Event()

    def search(board, depth, cancel):
        entered.set()
        assert release.wait(3)
        return choose_move(board, 2)

    session = GameSession(search)
    try:
        session.show_analysis = True
        session.new_game(first_player=AI)
        session.poll()
        assert entered.wait(2)
        task = session._task
        assert task is not None
        update = SearchProgress(2, 9, 100, 10, 25, 5, (), 3)
        task.updates.put_nowait(update)
        session.poll()
        assert session.progress is update
        session.new_game(first_player=HUMAN)
        task.updates.put_nowait(update)
        session.poll()
        assert session.progress is None
        release.set()
        task.future.result(timeout=2)
        session.poll()
        assert session.analysis is None
        assert not session.replaying
        assert session.game.board == Board()
    finally:
        release.set()
        session.close()
