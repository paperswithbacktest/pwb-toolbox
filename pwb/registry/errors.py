class RegistryError(Exception):
    """Base class of every refusal."""


class ConfigError(RegistryError):
    pass


class DirtyTree(RegistryError):
    pass


class DuplicateRun(RegistryError):
    pass


class JournalError(RegistryError):
    pass


class JournalWarning(UserWarning):
    pass


class DuplicateRunWarning(UserWarning):
    pass


class SyncWarning(UserWarning):
    pass
