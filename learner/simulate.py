"""Simulated learners: proof that the profile really adapts (Team Work Plan v2, Role B).

These are SIMULATED students (not real people). Each answers correctly with a fixed or
changing probability; the answers go through the real LearnerProfile rules.
This tests the adaptation logic only, so no LLM is called here.

Run:  python -m learner.simulate
"""
import random

import pandas as pd

import bc_config as C
from learner.profile import LearnerProfile

LEARNERS = {
    "always_correct": lambda step: 1.0,
    "always_wrong": lambda step: 0.0,
    "seventy_percent": lambda step: 0.7,
    "improving": lambda step: min(0.95, 0.15 + 0.03 * step),   # 15% at start -> 95% later
}


def simulate(name, p_correct, steps=30, seed=C.SEED):
    rng = random.Random(seed)
    profile = LearnerProfile(C.LEARNING_TOPICS)
    rows = []
    for step in range(1, steps + 1):
        plan = profile.next_step()
        correct = rng.random() < p_correct(step)
        profile.update(plan["topic"], correct)
        rows.append({"learner": name, "step": step, "topic": plan["topic"],
                     "difficulty": plan["difficulty"], "reexplain": plan["reexplain"],
                     "correct": correct, "mastery_after": round(profile.mastery(plan["topic"]), 2)})
    return rows


def run_all(steps=30):
    rows = []
    for name, p in LEARNERS.items():
        rows += simulate(name, p, steps)
    df = pd.DataFrame(rows)
    summary = (df.groupby("learner")
               .agg(accuracy=("correct", "mean"),
                    easy=("difficulty", lambda s: (s == "easy").sum()),
                    medium=("difficulty", lambda s: (s == "medium").sum()),
                    hard=("difficulty", lambda s: (s == "hard").sum()),
                    reexplanations=("reexplain", "sum"),
                    topics_visited=("topic", "nunique"))
               .reset_index())
    level = {"easy": 0, "medium": 1, "hard": 2}
    jumps = {}                                       # a jump = more than one level within the same topic
    for name, part in df.groupby("learner"):
        steps = list(zip(part.topic, part.difficulty))
        jumps[name] = sum(t1 == t2 and abs(level[d2] - level[d1]) > 1 for (t1, d1), (t2, d2) in zip(steps, steps[1:]))
    summary["level_jumps_within_topic"] = summary.learner.map(jumps)
    return df, summary


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    level = {"easy": 0, "medium": 1, "hard": 2}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, part in df.groupby("learner"):
        axes[0].step(part["step"], part["difficulty"].map(level), where="post", label=name)
        axes[1].step(part["step"], part["topic"].map({t: i for i, t in enumerate(C.LEARNING_TOPICS)}),
                     where="post", label=name)
    axes[0].set_yticks([0, 1, 2], ["easy", "medium", "hard"]); axes[0].set_title("Difficulty chosen per step")
    axes[1].set_yticks(range(len(C.LEARNING_TOPICS)), C.LEARNING_TOPICS); axes[1].set_title("Topic per step")
    for ax in axes:
        ax.set_xlabel("step"); ax.legend(fontsize=7)
    fig.suptitle("Simulated learners (not real students)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    C.EVAL_B_DIR.mkdir(parents=True, exist_ok=True)
    steps_df, summary = run_all()
    steps_df.to_csv(C.EVAL_B_DIR / "simulated_learners_steps.csv", index=False)
    summary.to_csv(C.EVAL_B_DIR / "simulated_learners_summary.csv", index=False)
    plot(steps_df, C.EVAL_B_DIR / "simulated_learners.png")
    print(summary.to_string(index=False))
