# SPDX-License-Identifier: BSD-3-Clause
"""T36: eval_episode_stats.py with every command transition logged (opt-in wrapper; the evaluator is not changed).

Runs eval_episode_stats.py itself (runpy, as __main__, same arguments, same file) with episode_stats.EpisodeStats
replaced by cmd_transitions.LoggingEpisodeStats, which reads the simulator's base_velocity command term (command,
resampling timer, heading target) after every step. episodes.csv and episodes_summary.json are written by the unchanged
evaluator; this adds <out_csv stem>_cmd_intervals.csv and <out_csv stem>_cmd_summary.json (see cmd_transitions.py).
--out_csv is required. Usage: exactly as eval_episode_stats.py, with this file's path instead.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "eval_episode_stats.py")
AN = os.path.join(os.path.dirname(HERE), "model_based", "analysis")


def out_csv(argv):
    for i, a in enumerate(argv):
        if a == "--out_csv" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--out_csv="):
            return a.split("=", 1)[1]
    return None


def install(argv):
    """Replace episode_stats.EpisodeStats (before the evaluator imports it) and return the output stem."""
    out = out_csv(argv)
    if not out:
        raise SystemExit("[cmdlog] --out_csv is required (the transition files are written next to it)")
    if AN not in sys.path:
        sys.path.insert(0, AN)
    import episode_stats
    import cmd_transitions

    def source():
        # shortcut: reads the evaluator's local 'base' (env.unwrapped) found at EpisodeStats construction; the test pins
        # eval_episode_stats.py's sha256, so a change of that file fails the test before this can break silently
        base = cmd_transitions.LoggingEpisodeStats.base
        if base is None:
            return None
        term = base.command_manager.get_term("base_velocity")
        return term.command, getattr(term, "time_left", None), getattr(term, "heading_target", None)

    cls = cmd_transitions.LoggingEpisodeStats
    init = cls.__init__

    def init_with_base(self, *a, **k):
        init(self, *a, **k)
        cls.base = sys._getframe(1).f_locals.get("base")      # the caller is eval_episode_stats.main
    cls.base, cls.__init__, cls.source, cls.out_stem = None, init_with_base, staticmethod(source), os.path.splitext(out)[0]
    episode_stats.EpisodeStats = cls
    return cls.out_stem


def run(argv, evaluator=EVAL):
    install(argv)
    sys.argv = [evaluator] + list(argv)
    runpy.run_path(evaluator, run_name="__main__")


if __name__ == "__main__":
    run(sys.argv[1:])
