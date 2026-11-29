"""The engine is chosen once, before the backtesting package binds to it.

Every case that binds the package runs in a subprocess, because a bound package
cannot be unbound: ``BaseStrategy`` is a subclass of the chosen engine's
``Strategy`` from the moment ``pwb_toolbox.backtesting`` is imported.
"""

import importlib.util
import os
import subprocess
import sys
import unittest

from pwb_toolbox import engine

ENV = engine.ENV_VAR
LEGACY = engine.LEGACY_ENV_VAR


def _installed(name):
    return importlib.util.find_spec(name) is not None


def _run(code, engine_name=None, var=ENV):
    env = {k: v for k, v in os.environ.items() if k not in engine.ENV_VARS}
    if engine_name is not None:
        env[var] = engine_name
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    if proc.returncode:
        raise AssertionError(proc.stderr.strip().splitlines()[-1] if proc.stderr else proc.stdout)
    return proc.stdout.strip()


# The last two fields: what the name ``backtrader`` resolves to (the real package,
# Tradewind through the alias, or nothing), and whether tradewind is imported.
REPORT = (
    "import sys, pwb_toolbox.backtesting as b; "
    "print(b.engine_name(), b.bt.__name__, b.BaseStrategy.__mro__[1].__module__.split('.')[0], "
    "getattr(sys.modules.get('backtrader'), '__name__', None), 'tradewind' in sys.modules)"
)


class EngineSelectorTest(unittest.TestCase):
    def test_names_are_validated(self):
        with self.assertRaises(ValueError):
            engine.select("zipline")
        self.assertEqual(engine._normalise(" Tradewind "), "tradewind")
        self.assertIn(engine.name(), engine.ENGINES)

    @unittest.skipUnless(_installed("tradewind"), "tradewind not installed")
    def test_default_is_tradewind_and_backtrader_is_its_alias(self):
        # 0.1.56: Tradewind by default; the name backtrader resolves to it, the real
        # package is never imported.
        self.assertEqual(engine.DEFAULT, "tradewind")
        self.assertEqual(_run(REPORT), "tradewind tradewind tradewind tradewind True")

    @unittest.skipUnless(_installed("backtrader"), "backtrader not installed")
    def test_pwb_engine_backtrader_is_the_way_back(self):
        self.assertEqual(
            _run(REPORT, "backtrader"), "backtrader backtrader backtrader backtrader False"
        )

    @unittest.skipUnless(_installed("backtrader"), "backtrader not installed")
    def test_legacy_variable_is_still_read(self):
        self.assertEqual(
            _run(REPORT, "backtrader", var=LEGACY),
            "backtrader backtrader backtrader backtrader False",
        )

    @unittest.skipUnless(_installed("backtrader") and _installed("tradewind"), "both engines")
    def test_pwb_engine_wins_over_the_legacy_variable(self):
        env = {k: v for k, v in os.environ.items() if k not in engine.ENV_VARS}
        env.update({ENV: "backtrader", LEGACY: "tradewind"})
        proc = subprocess.run([sys.executable, "-c", REPORT], env=env, capture_output=True,
                              text=True, check=False)
        self.assertEqual(proc.stdout.strip(), "backtrader backtrader backtrader backtrader False",
                         proc.stderr)

    @unittest.skipUnless(_installed("backtrader") and _installed("tradewind"), "both engines")
    def test_backtrader_imported_first_warns_instead_of_mixing_silently(self):
        code = (
            "import warnings; warnings.simplefilter('error', RuntimeWarning)\n"
            "import backtrader\n"
            "try:\n    import pwb_toolbox.backtesting\n"
            "except RuntimeWarning as exc:\n    print('warned', 'PWB_ENGINE=backtrader' in str(exc))\n"
        )
        self.assertEqual(_run(code), "warned True")

    @unittest.skipUnless(_installed("tradewind"), "tradewind not installed")
    def test_environment_picks_tradewind_without_importing_backtrader(self):
        self.assertEqual(
            _run(REPORT, "tradewind"), "tradewind tradewind tradewind tradewind True"
        )

    @unittest.skipUnless(_installed("backtrader"), "backtrader not installed")
    def test_select_before_import_wins_over_the_default(self):
        code = "import pwb_toolbox.engine as e; e.select('backtrader'); " + REPORT
        self.assertEqual(_run(code), "backtrader backtrader backtrader backtrader False")

    @unittest.skipUnless(_installed("tradewind"), "tradewind not installed")
    def test_select_after_import_is_refused(self):
        code = (
            "import pwb_toolbox.engine as e, pwb_toolbox.backtesting\n"
            "try:\n    e.select('backtrader')\n"
            "except RuntimeError as exc:\n    print('refused')\n"
        )
        self.assertEqual(_run(code, "tradewind"), "refused")

    @unittest.skipUnless(_installed("tradewind"), "tradewind not installed")
    def test_array_feed_is_the_engines_pandas_feed_on_tradewind(self):
        code = (
            "import pwb_toolbox.backtesting as b; from pwb_toolbox.backtesting.feeds import ArrayPandasData; "
            "print(ArrayPandasData is b.bt.feeds.PandasData)"
        )
        self.assertEqual(_run(code, "tradewind"), "True")

    def test_unknown_engine_in_the_environment_is_an_error(self):
        proc = subprocess.run(
            [sys.executable, "-c", "import pwb_toolbox.backtesting"],
            env={**{k: v for k, v in os.environ.items() if k not in engine.ENV_VARS}, ENV: "zipline"},
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("unknown backtest engine", proc.stderr)


if __name__ == "__main__":
    unittest.main()
