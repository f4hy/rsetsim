"""rsetsim: Rust-backed exact set similarity search and all-pairs join."""

from ._rsetsim import SearchIndex, __version__, all_pairs

__all__ = ["SearchIndex", "all_pairs", "__version__"]
