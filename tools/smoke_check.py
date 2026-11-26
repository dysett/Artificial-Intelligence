"""Exercise the real entry point and render screens without a desktop.

Run from the repository root: python -m tools.smoke_check
Only screenshots in artifacts/ are written. This is not manual UI testing.
"""

import os
from pathlib import Path
import subprocess
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import pygame

from src.ai import choose_move
from src.constants import AI, HARD_TIME_LIMIT, HUMAN
from src.game import Board, Game
from src.ui import Application


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    output = root / "artifacts"
    output.mkdir(exist_ok=True)
    # Start exactly `python main.py` in a separate process. Python's standard
    # sitecustomize hook posts QUIT after the display starts, without changing
    # production code or terminating the process before its cleanup executes.
    hook_dir = output / "startup_hook"
    hook_dir.mkdir(exist_ok=True)
    hook_file = hook_dir / "sitecustomize.py"
    hook_file.write_text('''from threading import Thread
from time import monotonic, sleep
def close_window():
    import pygame
    deadline = monotonic() + 5
    while monotonic() < deadline:
        if pygame.display.get_init() and pygame.display.get_surface() is not None:
            sleep(0.15)
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            return
        sleep(0.01)
    raise RuntimeError("main.py did not initialize its display")
Thread(target=close_window, daemon=True).start()
''', encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(hook_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        subprocess.run([sys.executable, "main.py"], cwd=root, env=env,
                       timeout=10, check=True)
    finally:
        hook_file.unlink()
        hook_dir.rmdir()
    print("python main.py: запуск і завершення через подію QUIT — OK")

    app = Application()
    try:
        app.draw()
        pygame.image.save(app.screen, str(output / "menu.png"))
        app._activate("start")
        board = Board()
        for index, col in enumerate((3, 2, 3, 4, 2, 4, 5)):
            board = board.drop(col, HUMAN if index % 2 == 0 else AI)
        app.session.game = Game(board, HUMAN)
        app.session.stats = choose_move(board, 4).stats
        app.draw()
        pygame.image.save(app.screen, str(output / "game.png"))
        result = choose_move(board, 4)
        app.session.game = Game(board, AI)
        app.session.analysis = result
        app.session.analysis_board = board
        app.session.stats = result.stats
        app.session.replaying = True
        app.session.replay_paused = True
        app.draw()
        pygame.image.save(app.screen, str(output / "analysis.png"))
        updates = []
        choose_move(board, 9, iterative=True, time_limit=HARD_TIME_LIMIT, progress=updates.append)
        app.session._clear_analysis()
        app.session.difficulty = "Складний"
        app.session.analysis_board = board
        app.session.progress = next(update for update in reversed(updates)
                                    if update.current_column is not None and update.candidates)
        app.draw()
        pygame.image.save(app.screen, str(output / "search-progress.png"))
        app.session._clear_analysis()
        for name, winner in (("human-win", HUMAN), ("ai-win", AI)):
            board = Board()
            for column in range(4):
                board = board.drop(column, winner)
            app.session.game = Game(board, winner)
            app.draw()
            pygame.image.save(app.screen, str(output / f"{name}.png"))
        draw = Board(tuple((1, 1, 2, 2, 1, 1, 2) if row % 2 == 0
                          else (2, 2, 1, 1, 2, 2, 1) for row in range(6)))
        app.session.game = Game(draw)
        app.draw()
        pygame.image.save(app.screen, str(output / "draw.png"))
    finally:
        app.close()
    print(f"Знімки семи екранів: {output}")


if __name__ == "__main__":
    main()
