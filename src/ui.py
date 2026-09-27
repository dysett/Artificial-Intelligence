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
    WIN_HIGHLIGHT,
)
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
        pygame.display.set_caption("Чотири в ряд — Основи штучного інтелекту")
        self.clock = pygame.time.Clock()
        # System fonts support Ukrainian glyphs on Windows and Linux.
        font_name = pygame.font.match_font("segoeui,dejavusans,arial")
        self.fonts = {size: pygame.font.Font(font_name, size) for size in (16, 18, 20, 24, 28, 38, 52)}
        self.session = GameSession()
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
            return [Button(pygame.Rect(736, 621, 336, 48), "Нова гра", "restart", primary=True),
                    Button(pygame.Rect(736, 681, 336, 44), "До налаштувань", "settings")]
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

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            if self.menu:
                self.running = False
            else:
                self._activate("settings")
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for button in self.buttons():
                if button.rect.collidepoint(event.pos):
                    self._activate(button.action)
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
        self._text("Грайте. Плануйте. Досліджуйте ШІ.", WINDOW_WIDTH // 2, 185, 24, MUTED, True)
        pygame.draw.rect(self.screen, PANEL, (280, 255, 560, 440), border_radius=24)
        self._text("Рівень складності", 312, 285, 24)
        self._text("Хто ходить першим?", 312, 415, 24)
        self._text("Minimax · Alpha-Beta · евристика", WINDOW_WIDTH // 2, 548, 18, MUTED, True)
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
        board = self.session.game.board
        winner = board.winner
        winning = board.winning_cells(winner) if winner is not None else ()
        mouse_x, mouse_y = pygame.mouse.get_pos()
        hover_col = (mouse_x - BOARD_LEFT) // CELL_SIZE
        hover = (self.session.can_human_play and 0 <= hover_col < COLUMNS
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
        if self.session.falling is not None:
            token = self.session.falling
            start = BOARD_TOP - CELL_SIZE // 2
            target = BOARD_TOP + token.row * CELL_SIZE + CELL_SIZE // 2
            progress = min(self.animation_time / DROP_DURATION, 1.0)
            # Accelerating fall; board mask keeps the token behind the blue grid.
            y = round(start + (target - start) * progress * progress)
            self._token((BOARD_LEFT + token.column * CELL_SIZE + CELL_SIZE // 2, y), token.player)
        self.screen.blit(self.board_mask, (BOARD_LEFT, BOARD_TOP))
        for col in range(COLUMNS):
            self._text(str(col + 1), BOARD_LEFT + col * CELL_SIZE + CELL_SIZE // 2,
                       BOARD_TOP + BOARD_HEIGHT + 12, 18, MUTED, True)

    def _draw_game(self) -> None:
        self._text("Чотири в ряд", 48, 29, 38)
        color = ACCENT if self.session.game.board.is_terminal else TEXT
        self._text(self.session.status, 48, 85, 24, color)
        pygame.draw.circle(self.screen, HUMAN_COLOR, (755, 56), 9)
        self._text("Ви", 773, 42, 20)
        pygame.draw.circle(self.screen, AI_COLOR, (920, 56), 9)
        self._text("ШІ", 938, 42, 20)
        self._draw_board()
        pygame.draw.rect(self.screen, PANEL, (712, 139, 384, 458), border_radius=22)
        self._text("Рішення ШІ", 736, 161, 28)
        self._text("Складність: " + self.session.difficulty, 736, 209, 20, ACCENT)
        stats = self.session.stats
        lines = [
            f"Глибина: {stats.depth if stats else DIFFICULTIES[self.session.difficulty]}",
            f"Переглянуто вузлів: {stats.nodes:,}" if stats else "Переглянуто вузлів: —",
            f"Відсічень: {stats.cutoffs:,}" if stats else "Відсічень: —",
            f"Час: {stats.elapsed_ms:.1f} мс" if stats else "Час: —",
            f"Оцінка: {stats.score:+,}" if stats else "Оцінка: —",
        ]
        for i, line in enumerate(lines):
            self._text(line, 736, 259 + i * 38, 20)
        self._text("Більша оцінка — краща позиція ШІ.", 736, 463, 18, MUTED)
        self._text("Пошук: від центру до країв.", 736, 496, 18, MUTED)
        self._text("Натисніть на вільний стовпець.", 736, 536, 18, MUTED)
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
