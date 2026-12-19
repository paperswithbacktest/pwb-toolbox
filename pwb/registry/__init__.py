"""Local registry of backtest experiments.

    from pwb import registry

    run = registry.init(config={"lookback": 252}, why="...", fails_if="...")
    run.log(returns)

Payloads are written to ``outbox/``. They are sent to the site only by ``push`` (or
``python -m pwb.registry push``), or for a project whose ``registry.yml`` says ``sync: yes``.
Nothing happens without a ``.pwb/registry.yml`` file, and importing the package has no effect.

The package depends on numpy, pandas and PyYAML only; deflated Sharpe ratios also use
``pwb.research_statistics`` when it can be imported.
"""

from .api import Run, history, init, resume, save_book
from .errors import (ConfigError, DirtyTree, DuplicateRun, DuplicateRunWarning,
                     JournalError, JournalWarning,
                     RegistryError, SyncWarning)
from .sync import push

__all__ = ["init", "resume", "history", "save_book", "Run", "RegistryError", "ConfigError",
           "DirtyTree", "DuplicateRun", "DuplicateRunWarning", "JournalError",
           "JournalWarning", "SyncWarning", "push"]
