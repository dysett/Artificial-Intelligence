"""Ukrainian Pygame menu, board, falling animation, and search statistics."""

from dataclasses import dataclass
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from .constants import (
    ACCENT, AI, AI_COLOR, BACKGROUND, BOARD_COLOR, BOARD_HEIGHT, BOARD_LEFT,
    BOARD_TOP, BOARD_WIDTH, CELL_SIZE, COLUMNS, DEFAULT_DIFFICULTY,
    DIFFICULTIES, DROP_DURATION, EMPTY, FPS, HOLE_COLOR, HUMAN, HUMAN_COLOR,
    MUTED, PANEL, ROWS, TEXT, TOKEN_RADIUS, WINDOW_HEIGHT, WINDOW_WIDTH,
    WIN_HIGHLIGHT, WIN_SCORE,
)
from .ai import Candidate
from .game import Board
from .session import FallingToken, GameSession


@dataclass(frozen=True)
class Button:
    rect: pygame.Rect
    label: str
    action: str
    selected: bool = False
    primary: bool = False


class Application:
    def __init__(self) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Чотири в ряд")
        self.clock = pygame.time.Clock()
        # System fonts support Ukrainian glyphs on Windows and Linux.
        font_name = pygame.font.match_font("segoeui,dejavusans,arial")
        self.fonts = {size: pygame.font.Font(font_name, size) for size in (14, 16, 18, 20, 24, 28, 38, 52)}
        self.session = GameSession()
        self.session.show_analysis = True
        self.menu = True
        self.running = True
        self.difficulty = DEFAULT_DIFFICULTY
        self.first_player = HUMAN
        self.animation: FallingToken | None = None
        self.animation_time = 0.0
        self.board_mask = pygame.Surface((BOARD_WIDTH, BOARD_HEIGHT), pygame.SRCALPHA)
        pygame.draw.rect(self.board_mask, BOARD_COLOR, self.board_mask.get_rect(), border_radius=22)
        for row in range(ROWS):
            for col in range(COLUMNS):
                pygame.draw.circle(self.board_mask, (0, 0, 0, 0),
                                   (col * CELL_SIZE + CELL_SIZE // 2,
                                    row * CELL_SIZE + CELL_SIZE // 2), TOKEN_RADIUS)

    def buttons(self) -> list[Button]:
        if not self.menu:
            buttons = [
                Button(pygame.Rect(736, 554, 336, 34),
                       "Показ думок: " + ("увімкнено" if self.session.show_analysis else "вимкнено"),
                       "analysis", selected=self.session.show_analysis),
                Button(pygame.Rect(736, 647, 336, 42), "Нова гра", "restart", primary=True),
                Button(pygame.Rect(736, 701, 336, 38), "До налаштувань", "settings"),
            ]
            if self.session.replaying:
                buttons.extend([
                    Button(pygame.Rect(736, 602, 160, 34),
                           "Продовжити" if self.session.replay_paused else "Пауза", "pause"),
                    Button(pygame.Rect(912, 602, 160, 34), "Зробити хід", "skip"),
                ])
            return buttons
        buttons = [Button(pygame.Rect(312 + i * 170, 336, 156, 54), name,
                          "difficulty:" + name, self.difficulty == name)
                   for i, name in enumerate(DIFFICULTIES)]
        buttons.extend([
            Button(pygame.Rect(312, 466, 241, 54), "Гравець", "first:human", self.first_player == HUMAN),
            Button(pygame.Rect(568, 466, 241, 54), "ШІ", "first:ai", self.first_player == AI),
            Button(pygame.Rect(312, 592, 497, 60), "Почати гру", "start", primary=True),
        ])
        return buttons

    def _text(self, text: str, x: int, y: int, size: int = 20,
              color: tuple[int, int, int] = TEXT, center: bool = False) -> None:
        rendered = self.fonts[size].render(text, True, color)
        rect = rendered.get_rect(midtop=(x, y)) if center else rendered.get_rect(topleft=(x, y))
        self.screen.blit(rendered, rect)

    def _button(self, button: Button) -> None:
        hovered = button.rect.collidepoint(pygame.mouse.get_pos())
        color = ACCENT if button.primary or button.selected else BOARD_COLOR if hovered else PANEL
        pygame.draw.rect(self.screen, color, button.rect, border_radius=12)
        if not button.primary and not button.selected:
            pygame.draw.rect(self.screen, MUTED if hovered else BOARD_COLOR, button.rect, width=1, border_radius=12)
        label = self.fonts[20].render(button.label, True, BACKGROUND if button.primary or button.selected else TEXT)
        self.screen.blit(label, label.get_rect(center=button.rect.center))

    def _activate(self, action: str) -> None:
        if action.startswith("difficulty:"):
            self.difficulty = action.split(":", 1)[1]
        elif action.startswith("first:"):
            self.first_player = HUMAN if action.endswith("human") else AI
        elif action in ("start", "restart"):
            self.session.new_game(self.difficulty, self.first_player)
            self.menu = False
        elif action == "settings":
            self.session.show_settings()
            self.menu = True
        elif action == "analysis":
            self.session.show_analysis = not self.session.show_analysis
            if not self.session.show_analysis:
                self.session.skip_analysis()
        elif action == "pause" and self.session.replaying:
            self.session.replay_paused = not self.session.replay_paused
        elif action == "skip":
            self.session.skip_analysis()

    def _candidates(self) -> tuple[Candidate, ...]:
        if self.session.progress is not None:
            return self.session.progress.candidates
        if self.session.analysis is not None:
            return self.session.analysis.candidates
        return ()

    def _candidate_at(self, position: tuple[int, int]) -> Candidate | None:
        for candidate in self._candidates():
            if pygame.Rect(736 + candidate.column * 48, 328, 43, 111).collidepoint(position):
                return candidate
        return None

    def _preview_candidate(self) -> Candidate | None:
        if not self.session.show_analysis:
            return None
        hovered = self._candidate_at(pygame.mouse.get_pos())
        if hovered is not None:
            return hovered
        if self.session.replaying:
            return self.session.replay_candidate
        if self.session.progress is not None and self.session.progress.candidates:
            return self.session.progress.candidates[-1]
        return None

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            if self.menu:
                self.running = False
            else:
                self._activate("settings")
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            self._activate("pause")
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for button in self.buttons():
                if button.rect.collidepoint(event.pos):
                    self._activate(button.action)
                    return
            if not self.menu:
                candidate = self._candidate_at(event.pos)
                if candidate is not None:
                    self.session.inspect_candidate(candidate.column)
                    return
            x, y = event.pos
            if (not self.menu and BOARD_LEFT <= x < BOARD_LEFT + BOARD_WIDTH
                    and BOARD_TOP - CELL_SIZE <= y < BOARD_TOP + BOARD_HEIGHT):
                self.session.human_move((x - BOARD_LEFT) // CELL_SIZE)

    def step(self, elapsed: float) -> None:
        """One frame; callable with an artificial clock in headless tests."""
        for event in pygame.event.get():
            self.handle_event(event)
        if not self.running:
            return
        self.session.poll()
        # Hovering a candidate holds the replay so there is time to inspect it.
        if self._candidate_at(pygame.mouse.get_pos()) is None:
            self.session.advance_analysis(elapsed)
        falling = self.session.falling
        if falling is not self.animation:
            self.animation, self.animation_time = falling, 0.0
        elif falling is not None:
            self.animation_time += elapsed
            if self.animation_time >= DROP_DURATION:
                self.session.finish_animation(falling)
                self.animation = None
        self.draw()
        pygame.display.flip()

    def _draw_menu(self) -> None:
        self._text("ЛАБОРАТОРНА РОБОТА №1", WINDOW_WIDTH // 2, 72, 18, ACCENT, True)
        self._text("Чотири в ряд", WINDOW_WIDTH // 2, 115, 52, center=True)
        pygame.draw.rect(self.screen, PANEL, (280, 255, 560, 440), border_radius=24)
        self._text("Рівень складності", 312, 285, 24)
        self._text("Хто ходить першим?", 312, 415, 24)
        descriptions = {"Легкий": "Короткий пошук, іноді помиляється",
                        "Середній": "Планує на 4 півходи вперед",
                        "Складний": "Глибокий пошук до 9 півходів"}
        self._text(descriptions[self.difficulty], WINDOW_WIDTH // 2, 548, 18, MUTED, True)
        self._text("7 стовпців. 6 рядків. Зберіть 4 фішки підряд.", WINDOW_WIDTH // 2, 735, 20, MUTED, True)

    def _token(self, center: tuple[int, int], player: int, winning: bool = False) -> None:
        color = HUMAN_COLOR if player == HUMAN else AI_COLOR
        pygame.draw.circle(self.screen, color, center, TOKEN_RADIUS)
        inner = tuple(max(0, channel - 25) for channel in color)
        pygame.draw.circle(self.screen, inner, center, TOKEN_RADIUS - 7, width=2)
        pygame.draw.circle(self.screen, tuple(min(255, c + 30) for c in color),
                           (center[0] - 10, center[1] - 12), 6)
        if winning:
            pygame.draw.circle(self.screen, WIN_HIGHLIGHT, center, TOKEN_RADIUS - 3, width=4)

    def _draw_board(self) -> None:
        candidate = self._preview_candidate()
        preview = candidate is not None and self.session.analysis_board is not None
        board = self.session.analysis_board if preview else self.session.game.board
        assert board is not None
        winner = board.winner
        winning = board.winning_cells(winner) if winner is not None else ()
        mouse_x, mouse_y = pygame.mouse.get_pos()
        hover_col = (mouse_x - BOARD_LEFT) // CELL_SIZE
        hover = (not preview and self.session.can_human_play and 0 <= hover_col < COLUMNS
                 and BOARD_TOP - CELL_SIZE <= mouse_y < BOARD_TOP + BOARD_HEIGHT
                 and hover_col in board.legal_moves())
        for row in range(ROWS):
            for col in range(COLUMNS):
                center = (BOARD_LEFT + col * CELL_SIZE + CELL_SIZE // 2,
                          BOARD_TOP + row * CELL_SIZE + CELL_SIZE // 2)
                pygame.draw.circle(self.screen, (23, 48, 62) if hover and col == hover_col else HOLE_COLOR,
                                   center, TOKEN_RADIUS)
                if board.cells[row][col] != EMPTY:
                    self._token(center, board.cells[row][col], (row, col) in winning)
        if hover:
            self._token((BOARD_LEFT + hover_col * CELL_SIZE + CELL_SIZE // 2, BOARD_TOP - 46), HUMAN)
        if self.session.falling is not None and not preview:
            token = self.session.falling
            start = BOARD_TOP - CELL_SIZE // 2
            target = BOARD_TOP + token.row * CELL_SIZE + CELL_SIZE // 2
            progress = min(self.animation_time / DROP_DURATION, 1.0)
            # Accelerating fall; board mask keeps the token behind the blue grid.
            y = round(start + (target - start) * progress * progress)
            self._token((BOARD_LEFT + token.column * CELL_SIZE + CELL_SIZE // 2, y), token.player)
        self.screen.blit(self.board_mask, (BOARD_LEFT, BOARD_TOP))
        if preview and candidate is not None:
            self._draw_variation(board, candidate)
        for col in range(COLUMNS):
            self._text(str(col + 1), BOARD_LEFT + col * CELL_SIZE + CELL_SIZE // 2,
                       BOARD_TOP + BOARD_HEIGHT + 12, 18, MUTED, True)

    def _draw_variation(self, board: Board, candidate: Candidate) -> None:
        self._text(f"Уявний варіант: стовпець {candidate.column + 1}",
                   BOARD_LEFT, 126, 18, ACCENT)
        player = AI
        for number, col in enumerate(candidate.line, 1):
            if board.is_terminal or col not in board.legal_moves():
                break
            row = board.landing_row(col)
            center = (BOARD_LEFT + col * CELL_SIZE + CELL_SIZE // 2,
                      BOARD_TOP + row * CELL_SIZE + CELL_SIZE // 2)
            color = AI_COLOR if player == AI else HUMAN_COLOR
            ghost = pygame.Surface((TOKEN_RADIUS * 2, TOKEN_RADIUS * 2), pygame.SRCALPHA)
            pygame.draw.circle(ghost, (*color, 95), (TOKEN_RADIUS, TOKEN_RADIUS), TOKEN_RADIUS - 3)
            self.screen.blit(ghost, (center[0] - TOKEN_RADIUS, center[1] - TOKEN_RADIUS))
            pygame.draw.circle(self.screen, color, center, TOKEN_RADIUS - 3, width=2)
            label = self.fonts[24].render(str(number), True, TEXT)
            self.screen.blit(label, label.get_rect(center=center))
            board = board.drop(col, player)
            player = HUMAN if player == AI else AI

    @staticmethod
    def _score_label(candidate: Candidate) -> str:
        if candidate.score >= WIN_SCORE // 2:
            value = "+∞"
        elif candidate.score <= -WIN_SCORE // 2:
            value = "−∞"
        else:
            value = f"{candidate.score:+}"
        return ("≤" if candidate.bound == "upper" else "≥" if candidate.bound == "lower" else "") + value

    def _draw_analysis(self) -> None:
        pygame.draw.rect(self.screen, PANEL, (712, 139, 384, 458), border_radius=22)
        self._text("Як думає ШІ", 736, 156, 28)
        self._text("Складність: " + self.session.difficulty, 736, 198, 18, ACCENT)
        progress, stats = self.session.progress, self.session.stats
        depth = progress.depth if progress else stats.depth if stats else 0
        target = progress.target_depth if progress else DIFFICULTIES[self.session.difficulty]
        nodes = progress.nodes if progress else stats.nodes if stats else 0
        cutoffs = progress.cutoffs if progress else stats.cutoffs if stats else 0
        elapsed = progress.elapsed_ms if progress else stats.elapsed_ms if stats else 0
        hits = progress.cache_hits if progress else stats.cache_hits if stats else 0
        score = f"{stats.score:+,}" if stats and not progress else "—"
        self._text(f"Глибина: {depth} / {target}", 736, 232, 16)
        self._text(f"Час: {elapsed:.0f} мс", 912, 232, 16)
        self._text(f"Вузлів: {nodes:,}", 736, 256, 16)
        self._text(f"Відсічень: {cutoffs:,}", 912, 256, 16)
        self._text(f"З кешу: {hits:,}", 736, 280, 16)
        self._text("Оцінка: " + score, 912, 280, 16)
        self._text("Оцінки стовпців", 736, 308, 16, MUTED)
        choices = {candidate.column: candidate for candidate in self._candidates()}
        selected = self.session.analysis.column if self.session.analysis is not None else None
        preview = self._preview_candidate()
        current = progress.current_column if progress else preview.column if preview else None
        scale = max((min(abs(candidate.score), 500) for candidate in choices.values()), default=1) or 1
        pygame.draw.line(self.screen, BOARD_COLOR, (736, 389), (1072, 389))
        for col in range(COLUMNS):
            x = 736 + col * 48
            box = pygame.Rect(x, 328, 43, 111)
            if col == selected or col == current:
                pygame.draw.rect(self.screen, ACCENT if col == selected else AI_COLOR,
                                 box, width=2, border_radius=5)
            candidate = choices.get(col)
            if candidate is not None:
                height = max(2, round(min(abs(candidate.score), 500) / scale * 25))
                pygame.draw.rect(self.screen, ACCENT if candidate.score >= 0 else AI_COLOR,
                                 (x + 12, 389 - height if candidate.score >= 0 else 390, 19, height),
                                 border_radius=3)
                self._text(self._score_label(candidate), x + 21, 332, 14, TEXT, True)
            else:
                self._text("…" if progress else "—", x + 21, 358, 18, MUTED, True)
            self._text(str(col + 1), x + 21, 416, 16, MUTED, True)
        self._text("≤ — межа після відсічення; ±∞ — шкала виграшу", 736, 444, 14, MUTED)
        candidate = preview or self.session.replay_candidate
        if candidate is not None:
            line = [f"{'ШІ' if i % 2 == 0 else 'Ви'} {col + 1}"
                    for i, col in enumerate(candidate.line)]
            for row, begin in enumerate(range(0, min(len(line), 10), 5)):
                self._text(" → ".join(line[begin:begin + 5]), 736, 466 + row * 22, 16)
        else:
            self._text("Рожеві — ШІ, жовті — гравець.", 736, 466, 16, MUTED)
            self._text("Цифри на полі — порядок уявних ходів.", 736, 488, 16, MUTED)
        if progress:
            note = f"Аналіз стовпця {progress.current_column + 1}..." if progress.current_column is not None else "Завершення пошуку..."
        elif self.session.replaying:
            note = ("Пауза: оберіть стовпець або продовжіть." if self.session.replay_paused else
                    "Показ записаного аналізу. Пробіл — пауза.")
            if self.session.analysis is not None and self.session.replay_index >= len(self.session.analysis.candidates):
                note = f"Обрано стовпець {self.session.analysis.column + 1}."
        elif self.session.analysis is not None and self.session.analysis.reason == "easy":
            note = "Легкий рівень обрав слабший безпечний хід."
        elif self.session.analysis is not None and self.session.analysis.reason == "win":
            note = "Знайдено перемогу за один хід."
        elif self.session.analysis is not None and self.session.analysis.reason == "block":
            note = "Заблоковано негайну загрозу гравця."
        else:
            note = "Наведіть на оцінку, щоб побачити варіант."
        self._text(note, 736, 524, 14, ACCENT if self.session.replaying else MUTED)
        if not self.session.replaying:
            self._text("Більша оцінка — кращий результат для ШІ.", 736, 608, 16, MUTED)

    def _draw_game(self) -> None:
        self._text("Чотири в ряд", 48, 29, 38)
        color = ACCENT if self.session.game.board.is_terminal else TEXT
        self._text(self.session.status, 48, 85, 24, color)
        pygame.draw.circle(self.screen, HUMAN_COLOR, (755, 56), 9)
        self._text("Ви", 773, 42, 20)
        pygame.draw.circle(self.screen, AI_COLOR, (920, 56), 9)
        self._text("ШІ", 938, 42, 20)
        self._draw_board()
        self._draw_analysis()
        self._text("Зберіть чотири фішки підряд", 48, 768, 16, MUTED)
        self._text("Esc — до налаштувань", 890, 768, 16, MUTED)

    def draw(self) -> None:
        self.screen.fill(BACKGROUND)
        if self.menu:
            self._draw_menu()
        else:
            self._draw_game()
        for button in self.buttons():
            self._button(button)

    def close(self) -> None:
        try:
            self.session.close()
        finally:
            pygame.quit()


def run() -> None:
    app = Application()
    try:
        while app.running:
            app.step(app.clock.tick(FPS) / 1000)
    except KeyboardInterrupt:
        # Closing from the terminal should perform the same worker cleanup.
        app.running = False
    finally:
        app.close()
