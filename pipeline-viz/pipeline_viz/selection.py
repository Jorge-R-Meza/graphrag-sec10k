"""Chunk-selection state shared across views (st.session_state helpers)."""

from __future__ import annotations

import streamlit as st

_KEY = "selected_chunk_ids"


def get() -> list[str]:
    return st.session_state.get(_KEY, [])


def set_(chunk_ids: list[str]) -> None:
    st.session_state[_KEY] = list(dict.fromkeys(chunk_ids))  # dedupe, keep order


def clear() -> None:
    st.session_state[_KEY] = []


def summary(ix_name: str) -> str:
    n = len(get())
    if n == 0:
        return "no chunks selected"
    if n == 1:
        return f"1 chunk selected · {ix_name}"
    return f"{n} chunks selected · {ix_name}"
