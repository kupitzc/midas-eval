"""The base package must not require optional modeling extras to import."""

import subprocess
import sys
from textwrap import dedent


def test_models_import_without_optional_extras():
    # Simulate a base-only install even when the test runner has all extras.
    code = dedent(
        """
        import sys
        from importlib.abc import MetaPathFinder

        class BlockExtras(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {
                    "arviz", "numba", "nutpie", "pymc", "pytensor", "sklearn", "xlrd"
                }:
                    raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)

        sys.meta_path.insert(0, BlockExtras())
        from midas_eval.models import AgentMidasConfig, fit_cross_fitted_gbdt_offset
        assert AgentMidasConfig is not None

        try:
            fit_cross_fitted_gbdt_offset(None, None, None, None)
        except ImportError as exc:
            assert "midas-eval[benchmarks]" in str(exc)
        else:
            raise AssertionError("Expected missing benchmark extra to be reported")
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)
