"""Session state, dataset selection, cached queries and the shared sidebar filters."""

from __future__ import annotations

import importlib
import threading
import weakref
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
import streamlit as st

from jobscope.db.database import Database
from jobscope.db.filters import JobFilter
from jobscope.exceptions import JobScopeError
from jobscope.services import datasets

T = TypeVar("T")

ACTIVE_DB_KEY = "active_db_path"
PENDING_DB_KEY = "pending_active_db_path"  # set by the import page, applied on the next run
FILTER_KEYS = (
    "roles",
    "countries",
    "experience_levels",
    "employment_types",
    "remote",
    "keyword",
    "date_range",
)
_REMOTE_OPTIONS = {"any": "Any", "remote": "Remote only", "onsite": "Not remote"}
_DB_REGISTRY_LOCK = threading.Lock()
_OPEN_DBS: weakref.WeakSet[Database] = weakref.WeakSet()


# ------------------------------------------------------------------ database access
@st.cache_resource(show_spinner=False, max_entries=8)
def _open_database(path: str, mtime: float) -> Database:
    del mtime  # part of the cache key: a rebuilt file gets a fresh connection
    db = Database(Path(path))
    with _DB_REGISTRY_LOCK:
        _OPEN_DBS.add(db)
    return db


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def close_all_databases() -> None:
    """Release cached connections (needed before overwriting a database file on Windows)."""
    with _DB_REGISTRY_LOCK:
        dbs = list(_OPEN_DBS)
        _OPEN_DBS.clear()
    for db in dbs:
        db.close()
    _open_database.clear()
    cached_query.clear()


@st.cache_data(show_spinner=False, max_entries=512, ttl=3600)
def _available(_token: float) -> list[tuple[str, str]]:
    return [(d.name, str(d.path)) for d in datasets.ensure_default_dataset()]


def available_datasets() -> list[datasets.DatasetInfo]:
    """Datasets on disk (builds the bundled sample database on first run)."""
    processed = Path(datasets.get_settings().path("processed_dir"))
    token = max((_mtime(p) for p in processed.glob("*.duckdb")), default=0.0)
    return [datasets.DatasetInfo(name, Path(path)) for name, path in _available(token)]


def request_dataset_switch(path: Path) -> None:
    """Ask for ``path`` to become active on the next run (safe after widgets rendered)."""
    st.session_state[PENDING_DB_KEY] = str(path)


def _apply_pending_switch() -> None:
    pending = st.session_state.pop(PENDING_DB_KEY, None)
    if pending:
        st.session_state[ACTIVE_DB_KEY] = pending
        reset_filters()


def active_database() -> Database | None:
    """The database selected in the sidebar (or forced via JOBSCOPE_DB_PATH)."""
    _apply_pending_switch()
    forced = datasets.env_database()
    if forced is not None:
        path = forced
    else:
        options = available_datasets()
        if not options:
            return None
        paths = [str(d.path) for d in options]
        current = st.session_state.get(ACTIVE_DB_KEY)
        if current not in paths:
            current = paths[0]
            st.session_state[ACTIVE_DB_KEY] = current
        path = Path(current)
    try:
        return _open_database(str(path), _mtime(path))
    except JobScopeError as exc:
        st.error(f"Could not open the dataset: {exc}")
        return None


@st.cache_data(show_spinner=False, max_entries=512, ttl=3600)
def cached_query(
    db_path: str, mtime: float, module: str, func: str, args: tuple, kwargs: tuple
) -> Any:
    """Run ``module.func(db, *args, **kwargs)`` with Streamlit caching."""
    db = _open_database(db_path, mtime)
    fn = getattr(importlib.import_module(module), func)
    return fn(db, *args, **dict(kwargs))


def run(db: Database, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Cached call of an analytics function ``fn(db, ...)``. Arguments must be hashable."""
    return cached_query(
        str(db.path),
        _mtime(db.path),
        fn.__module__,
        fn.__name__,
        args,
        tuple(sorted(kwargs.items())),
    )


# ------------------------------------------------------------------ sidebar
def _persist(key: str) -> None:
    """Copy a widget value into a non-widget key so it survives page switches."""
    st.session_state[f"flt_{key}"] = st.session_state[f"_w_{key}"]


def _default(key: str, fallback: Any) -> Any:
    return st.session_state.get(f"flt_{key}", fallback)


def reset_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(f"flt_{key}", None)
        st.session_state.pop(f"_w_{key}", None)


def dataset_selector() -> None:
    """Sidebar dataset picker (hidden when only one dataset exists or one is forced)."""
    _apply_pending_switch()
    if datasets.env_database() is not None:
        return
    options = available_datasets()
    if len(options) <= 1:
        return
    labels = {str(d.path): d.label for d in options}
    if st.session_state.get(ACTIVE_DB_KEY) not in labels:
        st.session_state[ACTIVE_DB_KEY] = next(iter(labels))
    st.sidebar.selectbox(
        "Dataset",
        options=list(labels),
        format_func=labels.get,
        key=ACTIVE_DB_KEY,
        on_change=reset_filters,
        help="Switch between the bundled dataset and datasets you imported.",
    )


def sidebar_filters(db: Database, *, show_roles: bool = True) -> JobFilter:
    """Render the shared filter panel and return the resulting :class:`JobFilter`."""
    from jobscope.services.explorer import filter_options

    opts = run(db, filter_options)
    sb = st.sidebar
    sb.markdown("### Filters")

    def multi(key: str, label: str, options: list, help_text: str) -> tuple:
        valid = [v for v in _default(key, []) if v in options]
        value = sb.multiselect(
            label,
            options,
            default=valid,
            key=f"_w_{key}",
            on_change=_persist,
            args=(key,),
            placeholder="All",
            help=help_text,
        )
        return tuple(value)

    roles = multi("roles", "Role", opts["roles"], "Standardised role family.") if show_roles else ()
    countries = multi("countries", "Country", opts["countries"], "Country of the posting.")
    levels = multi(
        "experience_levels",
        "Seniority",
        opts["experience_levels"],
        "Inferred from title keywords when the source has no seniority field.",
    )
    types = multi(
        "employment_types",
        "Employment type",
        opts["employment_types"],
        "Primary employment type of the posting.",
    )
    remote = sb.radio(
        "Work mode",
        list(_REMOTE_OPTIONS),
        format_func=_REMOTE_OPTIONS.get,
        index=list(_REMOTE_OPTIONS).index(_default("remote", "any")),
        key="_w_remote",
        on_change=_persist,
        args=("remote",),
        horizontal=True,
    )
    keyword = sb.text_input(
        "Keyword",
        value=_default("keyword", ""),
        key="_w_keyword",
        on_change=_persist,
        args=("keyword",),
        placeholder="e.g. analyst, python",
        help="Matches title, company or skills.",
        max_chars=100,
    )
    lo, hi = opts["date_range"]
    date_from = date_to = None
    if pd.notna(lo) and pd.notna(hi) and lo != hi:
        lo_d, hi_d = pd.Timestamp(lo).date(), pd.Timestamp(hi).date()
        stored = _default("date_range", (lo_d, hi_d))
        picked = sb.date_input(
            "Posted between",
            value=stored,
            min_value=lo_d,
            max_value=hi_d,
            key="_w_date_range",
            on_change=_persist,
            args=("date_range",),
        )
        if isinstance(picked, (tuple, list)) and len(picked) == 2:
            date_from, date_to = picked
            if (date_from, date_to) == (lo_d, hi_d):
                date_from = date_to = None
    flt = JobFilter(
        roles=roles,
        countries=countries,
        experience_levels=levels,
        employment_types=types,
        remote=remote or "any",
        keyword=keyword or "",
        date_from=date_from if isinstance(date_from, date) else None,
        date_to=date_to if isinstance(date_to, date) else None,
    )
    if not flt.is_empty():
        sb.button("Reset filters", on_click=reset_filters, icon=":material/filter_alt_off:")
    return flt


def database_for(path: str) -> Database:
    """Cached read-only database for ``path`` (used by page-level resource caches)."""
    return _open_database(path, _mtime(Path(path)))


def file_mtime(path: Path) -> float:
    """Modification time used as a cache key (0.0 if missing)."""
    return _mtime(path)
