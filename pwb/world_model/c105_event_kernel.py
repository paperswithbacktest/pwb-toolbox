"""WM event identifiers and edge availability, shared across repositories."""

from base64 import b32encode
from hashlib import sha256


def event_id(kind: str, key: str) -> str:
    digest = sha256(f"pwb_event:{kind}:{key}".encode()).digest()
    return "E" + b32encode(digest).decode("ascii")[:12]


def edge_known_at(observation, identity, registration):
    """An event edge requires all three facts to be public."""
    return max(observation, identity, registration)
