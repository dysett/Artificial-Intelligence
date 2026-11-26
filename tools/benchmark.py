"""Run with python -m tools.benchmark; no Pygame or network required."""

from src.ai import choose_move
from src.constants import AI, DIFFICULTIES, HARD_TIME_LIMIT, HUMAN
from random import Random
from src.game import Board


def main() -> None:
    strategic = Board()
    for index, column in enumerate((0, 6, 3, 1, 2, 2, 0, 4, 2, 4, 0, 0, 5)):
        strategic = strategic.drop(column, HUMAN if index % 2 == 0 else AI)
    for title, board in (("Порожнє поле", Board()), ("Стратегічна позиція", strategic)):
        print(title)
        for label, depth in DIFFICULTIES.items():
            hard = label == "Складний"
            result = choose_move(board, depth, variety=label == "Легкий", rng=Random(0),
                                 iterative=hard, time_limit=HARD_TIME_LIMIT if hard else None)
            stats = result.stats
            print(f"  {label}: глибина={stats.depth}/{depth}, стовпець={result.column}, "
                  f"вузлів={stats.nodes}, відсічень={stats.cutoffs}, "
                  f"з кешу={stats.cache_hits}, час={stats.elapsed_ms:.1f} мс, оцінка={stats.score}")


if __name__ == "__main__":
    main()
