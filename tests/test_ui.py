"""Real Pygame drawing and mouse events through SDL's offscreen driver."""

import os
from threading import Event
from time import monotonic, sleep

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import pygame
import pytest

from src.constants import AI, BOARD_LEFT, BOARD_TOP, CELL_SIZE, DROP_DURATION, HUMAN
from src.ai import SearchCancelled, choose_move
from src.game import Board, Game
from src.ui import Application


@pytest.fixture
def app():
    application = Application()
    yield application
    application.close()


def click(app: Application, action: str) -> None:
    button = next(button for button in app.buttons() if button.action == action)
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=button.rect.center))
    app.step(0)


def test_menu_settings_ai_first_and_restart(app: Application) -> None:
    click(app, "difficulty:Легкий")
    click(app, "first:ai")
    click(app, "start")
    assert not app.menu
    assert app.session.difficulty == "Легкий"
    assert app.session.first_player == AI
    deadline = monotonic() + 3
    while app.session.falling is None and monotonic() < deadline:
        app.step(0.01)
        sleep(0.001)
    assert app.session.falling is not None
    app.step(DROP_DURATION + 0.01)
    assert app.session.game.turn == HUMAN
    assert app.session.game.board != Board()
    old_id = app.session.game_id
    click(app, "restart")
    assert app.session.game_id > old_id
    assert app.session.game.board == Board()
    click(app, "settings")
    assert app.menu and not app.session.active
    click(app, "difficulty:Складний")
    click(app, "first:human")
    click(app, "start")
    assert app.session.difficulty == "Складний"
    assert app.session.can_human_play


def test_mouse_drop_and_repeated_click_blocked(app: Application) -> None:
    click(app, "start")
    position = (BOARD_LEFT + CELL_SIZE // 2, BOARD_TOP + CELL_SIZE // 2)
    for _ in range(3):
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=position))
    app.step(0)
    assert app.session.game.board == Board()
    assert app.session.falling is not None
    app.step(DROP_DURATION + 0.01)
    assert app.session.game.board.cells[5][0] == HUMAN
    assert sum(cell != 0 for row in app.session.game.board.cells for cell in row) == 1


@pytest.mark.parametrize("winner", [HUMAN, AI])
def test_win_screen_draws_and_blocks_input(app: Application, winner: int, tmp_path) -> None:
    click(app, "start")
    board = Board()
    for col in range(4):
        board = board.drop(col, winner)
    app.session.game = Game(board, winner)
    app.step(0)
    pygame.image.save(app.screen, str(tmp_path / "win.png"))
    assert len(board.winning_cells(winner)) == 4
    assert not app.session.human_move(5)


def test_draw_screen(app: Application, draw_board: Board) -> None:
    click(app, "start")
    app.session.game = Game(draw_board)
    app.step(0)
    assert app.session.status == "Нічия"


def test_escape_and_quit_events(app: Application) -> None:
    click(app, "start")
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    app.step(0)
    assert app.menu
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    app.step(0)
    assert not app.running


def test_ui_processes_restart_and_settings_while_ai_worker_runs(app: Application) -> None:
    entered, stopped = Event(), Event()

    def slow_search(board, depth, cancel):
        entered.set()
        assert cancel.wait(3)
        stopped.set()
        raise SearchCancelled()

    app.session._search = slow_search
    click(app, "first:ai")
    click(app, "start")
    assert entered.wait(2)
    old_id = app.session.game_id
    click(app, "restart")
    assert app.session.game_id > old_id
    assert stopped.wait(2)
    click(app, "settings")
    assert app.menu
    assert app.session.game.board == Board()
    assert app.session.falling is None


def prepare_replay(app: Application) -> None:
    app.session._search = lambda board, depth, cancel: choose_move(board, 2, cancel)
    click(app, "first:ai")
    click(app, "start")
    deadline = monotonic() + 3
    while not app.session.replaying and monotonic() < deadline:
        app.step(0)
        sleep(0.001)
    assert app.session.replaying


def test_analysis_controls_pause_inspect_skip_and_disable(app: Application) -> None:
    prepare_replay(app)
    assert pygame.display.get_caption()[0] == "Чотири в ряд"
    click(app, "pause")
    assert app.session.replay_paused
    app.step(10)
    assert app.session.falling is None
    position = (736 + 21, 360)
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=position))
    app.step(0)
    assert app.session.replay_candidate.column == 0
    assert app._candidate_at(position).column == 0
    assert app._preview_candidate().column == 0
    click(app, "analysis")
    assert not app.session.show_analysis
    assert not app.session.replaying
    assert app.session.falling is not None
    assert app._preview_candidate() is None
    app.step(DROP_DURATION + 0.01)
    assert app.session.game.turn == HUMAN


def test_restart_during_ui_replay_never_adds_old_move(app: Application) -> None:
    prepare_replay(app)
    app.first_player = HUMAN
    click(app, "restart")
    app.step(10)
    assert app.session.game.board == Board()
    assert app.session.falling is None
    assert app.session.analysis is None
    assert app.session.can_human_play
