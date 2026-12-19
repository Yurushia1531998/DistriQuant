"""Compare the launchers against commands recorded before release cleanup."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import unittest

from cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
ARRAY = "run_llama2_qwen3_selfcos_c4_wikitext_seeds.sh"


def capture(script, task, *args, **settings):
    # Export a Bash function to intercept Python before it can load a model.
    command = r"""python3() { printf 'ARGV %s\n' "$*"; }
export -f python3
exec bash "$@"
"""
    output = subprocess.check_output(
        ["bash", "-c", command, "capture", script, *args],
        cwd=ROOT,
        text=True,
        env={"PATH": os.environ["PATH"], "SLURM_ARRAY_TASK_ID": str(task), **settings},
    )
    return next(line[5:] for line in output.splitlines() if line.startswith("ARGV "))


class LaunchTests(unittest.TestCase):
    def test_reference(self):
        commands = json.loads((ROOT / "tests/reference_commands.json").read_text())
        self.assertEqual(len(commands), 8)
        for task, command in enumerate(commands):
            args = build_parser().parse_args(shlex.split(command)[2:])
            script = "run_llama2.sh" if task < 4 else "run_qwen3.sh"
            self.assertEqual(capture(ARRAY, task), command)
            self.assertEqual(capture(script, 0, args.dataset, str(args.seed)), command)
            self.assertEqual(
                (
                    args.percdamp,
                    args.mask_search_whiten_rcond,
                    args.mask_search_enforce_max_tokens,
                ),
                (0.01, 1e-6, False),
            )

    def test_methods(self):
        for method in ("arb-rc", "arb-x", "our-x-whiten-mask-all"):
            for iterations in (1, 15):
                settings = {"METHOD": method}
                if iterations == 1:
                    settings["ARB_ITERATIONS"] = "1"
                cmd = capture(ARRAY, 4, **settings)
                args = build_parser().parse_args(shlex.split(cmd)[2:])
                self.assertEqual(args.low_quant_method, method)
                self.assertEqual(args.arb_iterations, iterations)
                self.assertEqual(args.salient_metric, "hessian")
                self.assertTrue(args.order2_group)
                if method != "our-x-whiten-mask-all":
                    self.assertEqual(
                        (args.mask_search_objective, args.up_lim), ("none", 50)
                    )

    def test_ablation(self):
        for task in range(14):
            cmd = capture("run_cba_reviewer_ablation_llama2_opt13b.sh", task)
            self.assertEqual(
                build_parser().parse_args(shlex.split(cmd)[2:]).using_AMP, 5
            )
