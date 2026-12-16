import sys


def main(job):
    if job in ("generate", "lock_Y"):
        from five.synthesis import generate, lock_y

        (generate if job == "generate" else lock_y)()
    elif job in ("evaluate", "export"):
        from five.report import evaluate_all, export

        (evaluate_all if job == "evaluate" else export)()
    else:
        from five.train import train

        train(job)


if __name__ == "__main__":
    main(sys.argv[1])
