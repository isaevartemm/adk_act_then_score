"""WebArena standalone evaluators.

Ported from evaluation_harness/evaluators.py.

The only changes from the original are:
  - Action and StateInfo are plain dicts instead of TypedDicts from browser_env
    (only the `answer` key is required on the last action for StringEvaluator).
  - Imports point to the local helper_functions module.
  - EvaluatorComb.__call__ accepts an optional CDPSession so that the caller
    can pass None when no live browser session is available.
"""
import collections
import html
import json
import logging
import time
import urllib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Union

from beartype import beartype
from nltk.tokenize import word_tokenize
from playwright.sync_api import CDPSession, Page

from .helper_functions import (
    PseudoPage,
    gitlab_get_project_memeber_role,
    llm_fuzzy_match,
    llm_ua_match,
    reddit_get_post_url,
    shopping_get_latest_order_url,
    shopping_get_sku_latest_review_author,
    shopping_get_sku_latest_review_rating,
)

# ---------------------------------------------------------------------------
# Lightweight type aliases – no dependency on browser_env
# ---------------------------------------------------------------------------

Action = dict
StateInfo = dict

Trajectory = list[Union[Action, StateInfo]]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base evaluator
# ---------------------------------------------------------------------------

class Evaluator(object):
    def __init__(self, eval_tag: str = "") -> None:
        self.eval_tag = eval_tag

    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Page | PseudoPage,
        client: CDPSession | None,
    ) -> float:
        raise NotImplementedError

    @staticmethod
    def get_last_action(trajectory: Trajectory) -> Action:
        try:
            last_action = trajectory[-1]
        except Exception:
            raise ValueError(
                "The last element of trajectory should be an action; "
                "add a fake stop action if needed."
            )
        return last_action  # type: ignore[return-value]

    @staticmethod
    def get_last_state(trajectory: Trajectory) -> StateInfo:
        try:
            last_state = trajectory[-2]
        except Exception:
            raise ValueError(
                "The second-last element of trajectory should be a state; "
                "add a fake stop action if needed."
            )
        return last_state  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# StringEvaluator
# ---------------------------------------------------------------------------

class StringEvaluator(Evaluator):
    """Check whether the answer is correct with:
    exact match: the answer is exactly the same as the reference answer
    must include: each phrase in the reference answer must be included in the answer
    fuzzy match: the answer is similar to the reference answer, using LLM judge
    """

    @staticmethod
    @beartype
    def clean_answer(answer: str) -> str:
        answer = answer.strip()
        if answer.startswith("'") and answer.endswith("'"):
            answer = answer[1:-1]
        elif answer.startswith('"') and answer.endswith('"'):
            answer = answer[1:-1]
        return answer.lower()

    @staticmethod
    @beartype
    def exact_match(ref: str, pred: str) -> float:
        return float(
            StringEvaluator.clean_answer(pred)
            == StringEvaluator.clean_answer(ref)
        )

    @staticmethod
    @beartype
    def must_include(ref: str, pred: str, tokenize: bool = False) -> float:
        clean_ref = StringEvaluator.clean_answer(ref)
        clean_pred = StringEvaluator.clean_answer(pred)
        if (
            tokenize
            and len(clean_ref) == 1
            and len(word_tokenize(clean_ref)) == 1
        ):
            tok_pred = word_tokenize(clean_pred)
            return float(clean_ref in tok_pred)
        else:
            return float(clean_ref in clean_pred)

    @staticmethod
    @beartype
    def fuzzy_match(ref: str, pred: str, intent: str) -> float:
        return llm_fuzzy_match(pred, ref, intent)

    @staticmethod
    @beartype
    def ua_match(ref: str, pred: str, intent: str) -> float:
        return llm_ua_match(pred, ref, intent)

    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Page | PseudoPage | None = None,
        client: CDPSession | None = None,
    ) -> float:
        with open(config_file, "r") as f:
            configs = json.load(f)

        last_action = self.get_last_action(trajectory)
        raw_answer = str(last_action.get("answer", "") or "")
        pred = self.clean_answer(last_action["answer"])

        if logger.isEnabledFor(logging.INFO):
            logger.info("StringEvaluator: raw last-action answer=%r", raw_answer)
            logger.info("StringEvaluator: prediction after clean_answer=%r", pred)

        ref_block = configs["eval"].get("reference_answers") or {}
        if logger.isEnabledFor(logging.INFO):
            if not ref_block:
                logger.info(
                    "StringEvaluator: reference_answers missing or empty — "
                    "no checks applied (score stays 1.0)"
                )
            else:
                logger.info(
                    "StringEvaluator: reference_answers approaches=%s",
                    list(ref_block.keys()),
                )

        score = 1.0
        for approach, value in ref_block.items():
            if score < 1.0:
                break
            match approach:
                case "exact_match":
                    part = self.exact_match(ref=value, pred=pred)
                    if logger.isEnabledFor(logging.INFO):
                        logger.info(
                            "StringEvaluator: exact_match ref=%r pred=%r -> %s",
                            str(value),
                            pred,
                            part,
                        )
                    score *= part

                case "must_include":
                    assert isinstance(value, list)
                    for must_value in value:
                        if score < 1.0:
                            break
                        tok = len(value) == 1
                        part = self.must_include(
                            ref=must_value,
                            pred=pred,
                            tokenize=tok,
                        )
                        if logger.isEnabledFor(logging.INFO):
                            logger.info(
                                "StringEvaluator: must_include ref=%r pred=%r "
                                "tokenize=%s -> %s",
                                str(must_value),
                                pred,
                                tok,
                                part,
                            )
                        score *= part
                case "fuzzy_match":
                    intent = configs["intent"]
                    if value == "N/A":
                        part = self.exact_match(ref=value, pred=pred)
                        if logger.isEnabledFor(logging.INFO):
                            logger.info(
                                "StringEvaluator: fuzzy_match branch N/A: "
                                "exact_match ref=%r pred=%r -> %s",
                                str(value),
                                pred,
                                part,
                            )
                        score *= part
                        if score < 1.0:
                            note = configs["eval"].get("string_note", "")
                            part_ua = self.ua_match(
                                intent=configs["intent"],
                                ref=note,
                                pred=pred,
                            )
                            if logger.isEnabledFor(logging.INFO):
                                logger.info(
                                    "StringEvaluator: ua_match string_note=%r pred=%r -> %s",
                                    note,
                                    pred,
                                    part_ua,
                                )
                            score = 1.0 * part_ua
                    else:
                        assert isinstance(value, list)
                        for reference in value:
                            if score < 1.0:
                                break
                            part = self.fuzzy_match(
                                ref=reference, pred=pred, intent=intent
                            )
                            if logger.isEnabledFor(logging.INFO):
                                logger.info(
                                    "StringEvaluator: fuzzy_match LLM ref=%r pred=%r -> %s",
                                    str(reference),
                                    pred,
                                    part,
                                )
                            score *= part
        if logger.isEnabledFor(logging.INFO):
            logger.info("StringEvaluator: final score=%s", score)
        return score


# ---------------------------------------------------------------------------
# URLEvaluator
# ---------------------------------------------------------------------------

class URLEvaluator(Evaluator):
    """Check URL matching."""

    @beartype
    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Page | PseudoPage,
        client: CDPSession | None = None,
    ) -> float:
        with open(config_file, "r") as f:
            configs = json.load(f)

        def clean_url(url: str) -> str:
            url = str(url)
            url = url.rstrip("/")
            return url

        def parse_url(url: str) -> tuple[str, dict[str, list[str]]]:
            parsed_url = urllib.parse.urlparse(url)
            base_path = parsed_url.netloc + parsed_url.path
            query = urllib.parse.parse_qs(parsed_url.query)
            return base_path, query

        def parse_urls(
            urls: list[str],
        ) -> tuple[list[str], dict[str, set[str]]]:
            base_paths = []
            queries: dict[str, set[str]] = collections.defaultdict(set)
            for url in urls:
                base_path, query = parse_url(url)
                base_paths.append(base_path)
                for k, v in query.items():
                    queries[k].update(v)
            return base_paths, queries

        pred = clean_url(page.url)
        ref_urls = configs["eval"]["reference_url"].split(" |OR| ")
        ref_urls = [clean_url(url) for url in ref_urls]
        matching_rule = configs["eval"].get("url_note", "GOLD in PRED")
        if logger.isEnabledFor(logging.INFO):
            logger.info("URLEvaluator: page.url (normalized)=%r", pred)
            logger.info("URLEvaluator: reference_url candidates=%r", ref_urls)
            logger.info("URLEvaluator: url_note / rule=%r", matching_rule)
        if matching_rule == "GOLD in PRED":
            ref_base_paths, ref_queries = parse_urls(ref_urls)
            pred_base_paths, pred_query = parse_url(pred)

            base_score = float(
                any(
                    ref_base_path in pred_base_paths
                    for ref_base_path in ref_base_paths
                )
            )
            query_score = 1.0
            for k, possible_values in ref_queries.items():
                query_score *= float(
                    any(
                        possible_ref_value in pred_query.get(k, [])
                        for possible_ref_value in possible_values
                    )
                )
            score = base_score * query_score
            if logger.isEnabledFor(logging.INFO):
                logger.info(
                    "URLEvaluator: GOLD in PRED base_score=%s query_score=%s -> %s",
                    base_score,
                    query_score,
                    score,
                )
        else:
            raise ValueError(f"Unknown matching rule: {matching_rule}")

        if logger.isEnabledFor(logging.INFO):
            logger.info("URLEvaluator: final score=%s", score)
        return score


# ---------------------------------------------------------------------------
# HTMLContentEvaluator
# ---------------------------------------------------------------------------

class HTMLContentEvaluator(Evaluator):
    """Check whether the contents appear in the page.

    When target_url is "last" the page object is used as-is (its HTML was
    pre-loaded by trajectory_loader).  When target_url is a live URL a
    dedicated headless Playwright session is opened just for that navigation,
    leaving the stored-HTML page completely untouched.
    """

    @staticmethod
    @contextmanager
    def _open_live_page(
        url: str, existing_page: "Page | PseudoPage"
    ) -> Generator[Page, None, None]:
        """Yield a page for *url*, reusing the existing browser."""
        raw_page: Page = (
            existing_page.original_page
            if isinstance(existing_page, PseudoPage)
            else existing_page
        )
        stored_html: str | None = (
            existing_page.stored_pages.get(url)
            if isinstance(existing_page, PseudoPage)
            else None
        )

        live_context = raw_page.context.browser.new_context()
        live_page: Page = live_context.new_page()
        try:
            if stored_html:
                live_page.set_content(stored_html, wait_until="domcontentloaded")
            else:
                live_page.goto(url, wait_until="domcontentloaded")
                time.sleep(3)
            yield live_page
        finally:
            live_context.close()

    @staticmethod
    def _eval_locator(eval_page: Page | PseudoPage, target: dict, locator: str) -> str:
        """Run *locator* against *eval_page* and return the selected text."""
        if not locator.strip():
            return eval_page.content()
        elif locator.startswith("document.") or locator.startswith("[...document."):
            if "prep_actions" in target:
                try:
                    for prep_action in target["prep_actions"]:
                        eval_page.evaluate(f"() => {prep_action}")
                except Exception:
                    pass
            try:
                result = str(eval_page.evaluate(f"() => {locator}"))
                return result if result else ""
            except Exception:
                return ""
        elif locator.startswith("func:"):
            func = locator.split("func:")[1]
            func = func.replace("__page__", "eval_page")
            return eval(func)  # noqa: S307
        else:
            raise ValueError(f"Unknown locator: {locator}")

    @beartype
    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Page | PseudoPage,
        client: CDPSession | None = None,
    ) -> float:
        with open(config_file, "r") as f:
            configs = json.load(f)

        targets = configs["eval"]["program_html"]

        if logger.isEnabledFor(logging.INFO):
            logger.info("HTMLContentEvaluator: %s program_html target(s)", len(targets))

        score = 1.0
        for ti, target in enumerate(targets):
            target_url: str = target["url"]
            if target_url.startswith("func"):
                func = target_url.split("func:")[1]
                func = func.replace("__last_url__", page.url)
                target_url = eval(func)  # noqa: S307

            locator: str = target["locator"]

            if logger.isEnabledFor(logging.INFO):
                loc_preview = locator if len(locator) <= 120 else locator[:117] + "..."
                logger.info(
                    "HTMLContentEvaluator: target[%s] url=%r locator_preview=%r",
                    ti,
                    target_url,
                    loc_preview,
                )

            if target_url != "last":
                with self._open_live_page(target_url, page) as live_page:
                    selected_element = self._eval_locator(live_page, target, locator)
            else:
                selected_element = self._eval_locator(page, target, locator)

            selected_element = html.unescape(selected_element)

            if "exact_match" in target["required_contents"]:
                required_contents = target["required_contents"]["exact_match"]
                cur_score = StringEvaluator.exact_match(
                    ref=required_contents, pred=selected_element
                )
                if logger.isEnabledFor(logging.INFO):
                    text_preview = (
                        selected_element
                        if len(selected_element) <= 200
                        else selected_element[:197] + "..."
                    )
                    logger.info(
                        "HTMLContentEvaluator: exact_match ref=%r selected_preview=%r -> %s",
                        str(required_contents),
                        text_preview,
                        cur_score,
                    )
                score *= float(cur_score)
            elif "must_include" in target["required_contents"]:
                required_contents = target["required_contents"]["must_include"]
                assert isinstance(required_contents, list)
                for content in required_contents:
                    content_or = content.split(" |OR| ")
                    cur_score = any(
                        StringEvaluator.must_include(
                            ref=c,
                            pred=selected_element,
                            tokenize=False,
                        )
                        for c in content_or
                    )
                    if logger.isEnabledFor(logging.INFO):
                        logger.info(
                            "HTMLContentEvaluator: must_include patterns=%r -> %s",
                            content_or,
                            cur_score,
                        )
                    score *= float(cur_score)
            else:
                raise ValueError(
                    f"Unknown required_contents: {target['required_contents'].keys()}"
                )
        if logger.isEnabledFor(logging.INFO):
            logger.info("HTMLContentEvaluator: final score=%s", score)
        return score


# ---------------------------------------------------------------------------
# Combinator and router
# ---------------------------------------------------------------------------

class EvaluatorComb:
    def __init__(self, evaluators: list[Evaluator]) -> None:
        self.evaluators = evaluators

    @beartype
    def __call__(
        self,
        trajectory: Trajectory,
        config_file: Path | str,
        page: Page | PseudoPage | None = None,
        client: CDPSession | None = None,
    ) -> float:
        score = 1.0
        for evaluator in self.evaluators:
            name = type(evaluator).__name__
            if logger.isEnabledFor(logging.INFO):
                logger.info("EvaluatorComb: calling %s", name)
            cur_score = evaluator(trajectory, config_file, page, client)  # type: ignore[arg-type]
            if logger.isEnabledFor(logging.INFO):
                logger.info("EvaluatorComb: %s returned %s (product so far: %s)", name, cur_score, score * cur_score)
            score *= cur_score
        if logger.isEnabledFor(logging.INFO):
            logger.info("EvaluatorComb: final combined score=%s", score)
        return score


@beartype
def evaluator_router(config_file: Path | str) -> EvaluatorComb:
    """Return the right EvaluatorComb for a given config file."""
    with open(config_file, "r") as f:
        configs = json.load(f)

    eval_types = configs["eval"]["eval_types"]
    if logger.isEnabledFor(logging.INFO):
        logger.info("evaluator_router: eval_types from config: %s", eval_types)
    evaluators: list[Evaluator] = []
    for eval_type in eval_types:
        match eval_type:
            case "string_match":
                evaluators.append(StringEvaluator())
            case "url_match":
                evaluators.append(URLEvaluator())
            case "program_html":
                evaluators.append(HTMLContentEvaluator())
            case _:
                raise ValueError(f"eval_type {eval_type} is not supported")

    return EvaluatorComb(evaluators)
