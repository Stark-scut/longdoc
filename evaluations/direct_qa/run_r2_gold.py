"""Evaluate Full-211 R2 with the same gold inputs and cn7 extractor as P3/P4."""
import run_p34_gold as runner


if __name__ == "__main__":
    runner.EXPERIMENTS = {
        "r2": (
            "full211_r2_seed2026",
            runner.PILOT / "full_211_repeat_seed2026_20261217_173646_2827741/checkpoint-211",
            [4, 5, 6, 7],
            18720,
        ),
    }
    runner.main()
