"""Script to automatically login each website"""
import argparse
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from playwright.sync_api import sync_playwright

from browser_env.env_config import (
    ACCOUNTS,
    GITLAB,
    REDDIT,
    SHOPPING,
    SHOPPING_ADMIN,
)

HEADLESS = True
SLOW_MO = 0

# Magento 2 admin login body classes — present when cookies are missing/invalid.
# Do not rely on keyword "Dashboard" alone: the login HTML can still mention
# "Dashboard" (scripts, links), so stale storage was mis-classified as valid.
_SHOPPING_ADMIN_LOGIN_MARKERS: tuple[str, ...] = (
    "adminhtml-auth-login",
    "page-layout-admin-login",
)


def is_magento_admin_login_page(html: str) -> bool:
    """True if *html* is the Magento admin sign-in screen."""
    return any(m in html for m in _SHOPPING_ADMIN_LOGIN_MARKERS)


SITES = ["gitlab", "shopping", "shopping_admin", "reddit"]
URLS = [
    f"{GITLAB}/-/profile",
    f"{SHOPPING}/wishlist/",
    f"{SHOPPING_ADMIN}/dashboard",
    f"{REDDIT}/user/{ACCOUNTS['reddit']['username']}/account",
]
EXACT_MATCH = [True, True, True, True]
KEYWORDS = ["", "", "Dashboard", "Delete"]


def is_expired(
    storage_state: Path,
    url: str,
    keyword: str,
    url_exact: bool = True,
    treat_login_page_as_expired: bool = False,
) -> bool:
    """Test whether the saved Playwright storage state is still valid for *url*."""
    if not storage_state.exists():
        return True

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, slow_mo=SLOW_MO)
        context = browser.new_context(storage_state=storage_state)
        page = context.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=90_000)
        except Exception:
            return True
        time.sleep(1)
        d_url = page.url
        content = page.content()
        browser.close()

    if treat_login_page_as_expired and is_magento_admin_login_page(content):
        return True
    if keyword:
        return keyword not in content
    if url_exact:
        return d_url != url
    return url not in d_url


def renew_comb(comb: list[str], auth_folder: str = "./.auth") -> None:
    context_manager = sync_playwright()
    playwright = context_manager.__enter__()
    browser = playwright.chromium.launch(headless=HEADLESS)
    context = browser.new_context()
    page = context.new_page()

    if "shopping" in comb:
        username = ACCOUNTS["shopping"]["username"]
        password = ACCOUNTS["shopping"]["password"]
        page.goto(f"{SHOPPING}/customer/account/login/")
        page.get_by_label("Email", exact=True).fill(username)
        page.get_by_label("Password", exact=True).fill(password)
        page.get_by_role("button", name="Sign In").click()

    if "reddit" in comb:
        username = ACCOUNTS["reddit"]["username"]
        password = ACCOUNTS["reddit"]["password"]
        page.goto(f"{REDDIT}/login")
        page.get_by_label("Username").fill(username)
        page.get_by_label("Password").fill(password)
        page.get_by_role("button", name="Log in").click()

    if "shopping_admin" in comb:
        username = ACCOUNTS["shopping_admin"]["username"]
        password = ACCOUNTS["shopping_admin"]["password"]
        page.goto(f"{SHOPPING_ADMIN}")
        page.get_by_placeholder("user name").fill(username)
        page.get_by_placeholder("password").fill(password)
        page.get_by_role("button", name="Sign in").click()

    if "gitlab" in comb:
        username = ACCOUNTS["gitlab"]["username"]
        password = ACCOUNTS["gitlab"]["password"]
        page.goto(f"{GITLAB}/users/sign_in")
        page.get_by_test_id("username-field").click()
        page.get_by_test_id("username-field").fill(username)
        page.get_by_test_id("username-field").press("Tab")
        page.get_by_test_id("password-field").fill(password)
        page.get_by_test_id("sign-in-button").click()

    context.storage_state(path=f"{auth_folder}/{'.'.join(comb)}_state.json")

    context_manager.__exit__()


def get_site_comb_from_filepath(file_path: str) -> list[str]:
    comb = os.path.basename(file_path).rsplit("_", 1)[0].split(".")
    return comb


def ensure_auth(auth_folder: str = "./.auth") -> None:
    """
    Ensure authentication state files exist and are valid for all single-site
    combos (used by evaluation). Creates auth_folder if needed; renews only
    sites that are missing or expired. Call this before running evaluation
    so that storage_state paths in eval configs resolve.
    """
    os.makedirs(auth_folder, exist_ok=True)
    for i, site in enumerate(SITES):
        state_path = Path(auth_folder) / f"{site}_state.json"
        url = URLS[i]
        keyword = KEYWORDS[i]
        url_exact = EXACT_MATCH[i]
        if is_expired(
            state_path,
            url,
            keyword,
            url_exact,
            site == "shopping_admin",
        ):
            renew_comb([site], auth_folder=auth_folder)


def main(auth_folder: str = "./.auth") -> None:
    pairs = list(combinations(SITES, 2))

    max_workers = 8
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for pair in pairs:
            # TODO[shuyanzh] auth don't work on these two sites
            if "reddit" in pair and (
                "shopping" in pair or "shopping_admin" in pair
            ):
                continue
            executor.submit(
                renew_comb, list(sorted(pair)), auth_folder=auth_folder
            )

        for site in SITES:
            executor.submit(renew_comb, [site], auth_folder=auth_folder)

    futures = []
    cookie_files = list(glob.glob(f"{auth_folder}/*.json"))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for c_file in cookie_files:
            comb = get_site_comb_from_filepath(c_file)
            for cur_site in comb:
                url = URLS[SITES.index(cur_site)]
                keyword = KEYWORDS[SITES.index(cur_site)]
                match = EXACT_MATCH[SITES.index(cur_site)]
                future = executor.submit(
                    is_expired,
                    Path(c_file),
                    url,
                    keyword,
                    match,
                    cur_site == "shopping_admin",
                )
                futures.append(future)

    for i, future in enumerate(futures):
        assert not future.result(), f"Cookie {cookie_files[i]} expired."


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--site_list", nargs="+", default=[])
    parser.add_argument("--auth_folder", type=str, default="./.auth")
    args = parser.parse_args()
    if not args.site_list:
        main()
    else:
        if "all" in args.site_list:
            main(auth_folder=args.auth_folder)
        else:
            renew_comb(args.site_list, auth_folder=args.auth_folder)
