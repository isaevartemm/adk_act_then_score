# -----------------------------------------------------------------------------
# Mirrors WebArena ``browser_env/env_config.py`` URLs + ACCOUNTS layout.
#
# Avoid import-time asserts (upstream aborts if any URL is unset) so importing
# ``scripts.auto_login`` works when only a subset of endpoints is configured.
# -----------------------------------------------------------------------------

from __future__ import annotations

import os


def _e(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


REDDIT = _e("REDDIT", "")
SHOPPING = _e("SHOPPING", "")
SHOPPING_ADMIN = _e("SHOPPING_ADMIN", "")
GITLAB = _e("GITLAB", "")
WIKIPEDIA = _e("WIKIPEDIA", "")
MAP = _e("MAP", "")
HOMEPAGE = _e("HOMEPAGE", "")

ACCOUNTS = {
    "reddit": {
        "username": _e("REDDIT_USERNAME", "MarvelsGrantMan136"),
        "password": _e("REDDIT_PASSWORD", "test1234"),
    },
    "gitlab": {
        "username": _e("GITLAB_USERNAME", "byteblaze"),
        "password": _e("GITLAB_PASSWORD", "hello1234"),
    },
    "shopping": {
        "username": _e("SHOPPING_USERNAME", "emma.lopez@gmail.com"),
        "password": _e("SHOPPING_PASSWORD", "Password.123"),
    },
    "shopping_admin": {
        "username": _e("MAGENTO_ADMIN_USERNAME", _e("SHOPPING_ADMIN_USERNAME", "admin")),
        "password": _e("MAGENTO_ADMIN_PASSWORD", _e("SHOPPING_ADMIN_PASSWORD", "admin1234")),
    },
    "shopping_site_admin": {
        "username": _e("SHOPPING_SITE_ADMIN_USERNAME", "admin"),
        "password": _e("SHOPPING_SITE_ADMIN_PASSWORD", "admin1234"),
    },
}
