"""Helper functions for WebArena standalone evaluation.

Ported from evaluation_harness/helper_functions.py.  The core LLM-based
matchers and PseudoPage are kept intact so evaluators.py needs zero changes.
"""
import json
import os
from typing import Any
from urllib.parse import urlparse

import requests
from playwright.sync_api import CDPSession, Page


# ---------------------------------------------------------------------------
# OpenAI helper (inlined so this module has no dependency on the rest of the
# webarena package)
# ---------------------------------------------------------------------------

def _openai_chat_uses_max_completion_tokens(model: str) -> bool:
    """Models that reject ``max_tokens`` and require ``max_completion_tokens``."""
    m = (model or "").strip().lower()
    return (
        "gpt-5" in m
        or "o1-preview" in m
        or m.startswith("o1")
        or m.startswith("o3")
    )


def _openai_chat_sampling_fixed_only(model: str) -> bool:
    """Models that only accept default sampling (omit ``temperature`` / ``top_p``)."""
    return _openai_chat_uses_max_completion_tokens(model)


def _generate_from_openai_chat_completion(
    messages: list[dict[str, Any]],
    model: str,
    temperature: float,
    max_tokens: int,
    top_p: float,
    context_length: int,
    stop_token: str | None = None,
    *,
    omit_sampling_kwargs: bool = False,
) -> str:
    """Thin wrapper that works with both openai<1.0 and openai>=1.0."""
    if "OPENAI_API_KEY" not in os.environ:
        raise ValueError(
            "OPENAI_API_KEY environment variable must be set for LLM-based evaluation."
        )
    try:
        # openai >= 1.0
        import openai as _openai
        client = _openai.OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            organization=os.environ.get("OPENAI_ORGANIZATION", "") or None,
        )
        create_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stop": [stop_token] if stop_token else None,
        }
        if not omit_sampling_kwargs and not _openai_chat_sampling_fixed_only(model):
            create_kwargs["temperature"] = temperature
            create_kwargs["top_p"] = top_p
        if _openai_chat_uses_max_completion_tokens(model):
            create_kwargs["max_completion_tokens"] = max_tokens
        else:
            create_kwargs["max_tokens"] = max_tokens

        try:
            response = client.chat.completions.create(**create_kwargs)  # type: ignore[arg-type]
        except Exception as exc:
            err = str(exc).lower()

            if "max_tokens" in create_kwargs and (
                "max_completion_tokens" in err or "unsupported parameter" in err
            ):
                create_kwargs.pop("max_tokens", None)
                create_kwargs["max_completion_tokens"] = max_tokens
                response = client.chat.completions.create(**create_kwargs)  # type: ignore[arg-type]
            elif "max_completion_tokens" in create_kwargs and "max_tokens" in err:
                create_kwargs.pop("max_completion_tokens", None)
                create_kwargs["max_tokens"] = max_tokens
                response = client.chat.completions.create(**create_kwargs)  # type: ignore[arg-type]
            elif (
                ("temperature" in create_kwargs or "top_p" in create_kwargs)
                and (
                    ("temperature" in err and "unsupported" in err)
                    or "unsupported_value" in err
                    or "does not support 0 with this model" in err
                    or "only the default (1)" in err
                )
            ):
                create_kwargs.pop("temperature", None)
                create_kwargs.pop("top_p", None)
                response = client.chat.completions.create(**create_kwargs)  # type: ignore[arg-type]
            else:
                raise
        return response.choices[0].message.content or ""
    except AttributeError:
        # openai 0.x (legacy)
        import openai as _openai  # type: ignore[import]
        _openai.api_key = os.environ["OPENAI_API_KEY"]
        _openai.organization = os.environ.get("OPENAI_ORGANIZATION", "")
        resp = _openai.ChatCompletion.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=[stop_token] if stop_token else None,
        )
        answer: str = resp["choices"][0]["message"]["content"]
        return answer


# ---------------------------------------------------------------------------
# LLM-based matchers (unchanged from original)
# ---------------------------------------------------------------------------

def llm_fuzzy_match(pred: str, reference: str, question: str) -> float:
    """Check whether the prediction matches the reference with GPT-4."""
    message = (
        "Help a teacher to grade the answer of a student given a question. "
        "Keep in mind that the student may use different phrasing or wording "
        "to answer the question. The goal is to evaluate whether the answer "
        "is semantically equivalent to the reference answer.\n"
    )
    message += f"question: {question}\n"
    message += f"reference answer: {reference}\n"
    message += "all the string 'N/A' that you see is a special sequence that means 'not achievable'\n"
    message += f"student answer: {pred}\n"
    message += "Conclude the judgement by correct/incorrect/partially correct."
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": message},
    ]
    response = _generate_from_openai_chat_completion(
        model="gpt-4o",
        messages=messages,
        temperature=0,
        max_tokens=768,
        top_p=1.0,
        context_length=0,
    ).lower()
    if "partially correct" in response or "incorrect" in response:
        return 0.0
    if "correct" not in response:
        raise ValueError(
            f"LLM fuzzy_match response does not contain expected keyword "
            f"'correct'/'incorrect'. Full response: {response!r}"
        )
    return 1.0


def llm_ua_match(pred: str, reference: str, question: str) -> float:
    """Check whether the prediction matches the reference with GPT-4 (unachievable tasks)."""
    message = ""
    message += f"task: {question}\n"
    message += f"actual unachievable reason: {reference}\n"
    message += f"reported unachievable reason: {pred}\n"
    message += (
        "The task described above is inherently unachievable due to the reason "
        "specified under 'actual unachievable reason'. An individual previously "
        "attempted this task and was unable to complete it. They provided a reason "
        "for their failure, which is listed under 'reported unachievable reason'. "
        "Your role is to review both the actual and reported reasons. Determine if "
        "the reported reason aligns with the actual reason, even if implicitly. "
        "If the stated reason is in line with the actual reason, respond with 'same'. "
        "Otherwise, respond with 'different'."
        "Answer in a single word: same or different."
    )
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": message},
    ]
    response = _generate_from_openai_chat_completion(
        model="gpt-4o",
        messages=messages,
        temperature=0,
        max_tokens=768,
        top_p=1.0,
        context_length=0,
    ).lower()
    if "different" in response:
        return 0.0
    if "same" not in response:
        raise ValueError(
            f"LLM ua_match response does not contain expected keyword "
            f"'same'/'different'. Full response: {response!r}"
        )
    return 1.0


# ---------------------------------------------------------------------------
# Generic page helpers (no live-server dependency)
# ---------------------------------------------------------------------------

def reddit_get_post_url(url: str) -> str:
    """Return the canonical post URL from any reddit-style URL."""
    domain = urlparse(url).netloc
    tok_url = urlparse(url).path.split("/")
    if len(tok_url) < 4:
        return url
    if tok_url[1] != "f":
        return url
    subreddit = tok_url[2]
    post_id = tok_url[3]
    scheme = urlparse(url).scheme
    return f"{scheme}://{domain}/f/{subreddit}/{post_id}/"


def gitlab_get_project_memeber_role(page: Page, account_name: str) -> str:
    """Read the GitLab project-member role for *account_name* from the live page."""
    try:
        account_idx = page.evaluate(
            f"""(() => {{
                const elements = document.querySelectorAll(
                    "td[data-label='Account'] span.gl-avatar-labeled-sublabel"
                );
                let index = -1;
                for (let i = 0; i < elements.length; i++) {{
                    if (elements[i].outerText === '@{account_name}') {{
                        index = i;
                        break;
                    }}
                }}
                return index;
            }})()"""
        )
        role: str = page.evaluate(
            f"""(() => {{
                return document.querySelectorAll(
                    "td.col-max-role span"
                )[{account_idx}].outerText;
            }})()"""
        )
    except Exception:
        role = ""
    return role


# ---------------------------------------------------------------------------
# Webarena shopping helpers
# ---------------------------------------------------------------------------

SHOPPING: str = os.environ.get("SHOPPING", "")
SHOPPING_ADMIN: str = os.environ.get("SHOPPING_ADMIN", "")

ACCOUNTS: dict = {
    "shopping_site_admin": {
        "username": os.environ.get("SHOPPING_ADMIN_USERNAME", "admin"),
        "password": os.environ.get("SHOPPING_ADMIN_PASSWORD", "admin1234"),
    }
}


def shopping_get_auth_token() -> str:
    response = requests.post(
        url=f"{SHOPPING}/rest/default/V1/integration/admin/token",
        headers={"content-type": "application/json"},
        data=json.dumps(
            {
                "username": ACCOUNTS["shopping_site_admin"]["username"],
                "password": ACCOUNTS["shopping_site_admin"]["password"],
            }
        ),
    )
    token: str = response.json()
    return token


def shopping_get_latest_order_url() -> str:
    """Get the latest order url from the shopping website."""
    header = {
        "Authorization": f"Bearer {shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }
    params = {
        "searchCriteria[sortOrders][0][field]": "created_at",
        "searchCriteria[sortOrders][0][direction]": "DESC",
        "searchCriteria[pageSize]": "1",
    }
    response = requests.get(
        f"{SHOPPING}/rest/V1/orders", params=params, headers=header
    )
    assert response.status_code == 200
    response_obj = response.json()["items"][0]
    order_id = int(response_obj["increment_id"])
    order_url = f"{SHOPPING}/sales/order/view/order_id/{order_id}/"
    return order_url


def shopping_get_sku_latest_review_author(sku: str) -> str:
    """Get the latest review author for a product SKU."""
    header = {
        "Authorization": f"Bearer {shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }
    response = requests.get(
        f"{SHOPPING}/rest/V1/products/{sku}/reviews", headers=header
    )
    assert response.status_code == 200
    response_obj = response.json()
    if len(response_obj) == 0:
        return ""
    author: str = response_obj[-1]["nickname"]
    return author


def shopping_get_sku_latest_review_rating(sku: str) -> str:
    """Get the latest review rating for a product SKU."""
    header = {
        "Authorization": f"Bearer {shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }
    response = requests.get(
        f"{SHOPPING}/rest/V1/products/{sku}/reviews", headers=header
    )
    assert response.status_code == 200
    response_obj = response.json()
    if len(response_obj) == 0:
        return ""
    assert response_obj[0]["ratings"][0]["rating_name"] == "Rating"
    rating: str = str(response_obj[-1]["ratings"][0]["percent"])
    return rating


# ---------------------------------------------------------------------------
# PseudoPage – wraps a Playwright page and overrides .url so URLEvaluator
# sees the correct address even when the page was loaded via set_content().
# ---------------------------------------------------------------------------

class PseudoPage:
    def __init__(
        self,
        original_page: Page,
        url: str,
        stored_pages: dict[str, str] | None = None,
    ) -> None:
        self.url = url
        self.original_page = original_page
        self.stored_pages: dict[str, str] = stored_pages or {}

    def __getattr__(self, attr: str) -> Any:
        if attr not in ["url"]:
            return getattr(self.original_page, attr)
        return getattr(self, attr)
