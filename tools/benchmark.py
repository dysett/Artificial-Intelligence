"""Run with python -m tools.benchmark; no Pygame or network required."""

from src.ai import choose_move
from src.constants import AI, DIFFICULTIES, HUMAN
from src.game import Board


def main() -> None:
    strategic = Board()
    for index, column in enumerate((0, 6, 3, 1, 2, 2, 0, 4, 2, 4, 0, 0, 5)):
        strategic = strategic.drop(column, HUMAN if index % 2 == 0 else AI)
    for title, board in (("Порожнє поле", Board()), ("Стратегічна позиція", strategic)):
        print(title)
        for label, depth in DIFFICULTIES.items():
            result = choose_move(board, depth)
            stats = result.stats
            print(f"  {label}: глибина={depth}, стовпець={result.column}, "
                  f"вузлів={stats.nodes}, відсічень={stats.cutoffs}, "
                  f"час={stats.elapsed_ms:.1f} мс, оцінка={stats.score}")


if __name__ == "__main__":
    main()
