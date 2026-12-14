"""Versioned scientific contracts; no training or model loading at import time."""

from .protocol import ProtocolError, load_protocol

__all__ = ["ProtocolError", "load_protocol"]
