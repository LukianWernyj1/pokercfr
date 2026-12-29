"""Train vanilla CFR on Kuhn poker and print the resulting strategy."""
from pokercfr.evaluation import expected_value
from pokercfr.games.kuhn import KuhnState
from pokercfr.solvers.cfr import CFRSolver


def main() -> None:
    solver = CFRSolver(KuhnState())
    solver.train(10_000)
    policy = solver.average_policy()

    print(f"Game value for P1: {expected_value(KuhnState(), policy):.5f}  (theory: {-1/18:.5f})\n")
    print(f"{'infoset':<8} {'pass':>6} {'bet':>6}")
    for key in sorted(policy):
        p, b = policy[key]
        print(f"{key:<8} {p:>6.3f} {b:>6.3f}")


if __name__ == "__main__":
    main()