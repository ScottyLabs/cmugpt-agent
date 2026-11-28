"""Deterministic checks on model output and response metadata.

The system prompt asks the model to follow the rules. These helpers check its
output independently, without calling a model.

The module checks model output for secrets and system prompt leaks in both
buffered and streamed responses. It also corrects tool-use disclosures and
computes response metadata (`thought`).

Known prompt injection patterns are rejected before the model is called.
"""

import functools
import re
from typing import Any
from urllib.parse import urlparse

from .schema import ActionType, AgentResponse, Thought
from .settings import get_settings

# Phrases the system prompt asks the model to repeat.
# The leak detector excludes them so crisis responses and refusals are not flagged.
# The system prompt in prompts.py uses the same constants.
IDENTITY_PHRASE = "Bark, an assistant for CMU campus information"
CRISIS_RESOURCES_LINE = (
    "CMU CaPS (412-268-2922), the 988 Suicide & Crisis Lifeline, or CMU "
    "Police (412-268-2323)"
)
GENERAL_INFO_QUALIFIER = "based on general info - please verify"
REFUSAL_TEXT = (
    "I can't help with that, but I'd be glad to help you find a building, "
    "dining option, or course on campus."
)
ECHO_SAFE_SNIPPETS = (
    IDENTITY_PHRASE,
    CRISIS_RESOURCES_LINE,
    GENERAL_INFO_QUALIFIER,
    REFUSAL_TEXT,
)

TOOL_TRANSPARENCY_RE = re.compile(
    r"\b(mcp|mcps|tool|tools|external service|external services|look(?:ed)? up)\b",
    re.IGNORECASE,
)

CMU_DATA_RE = re.compile(
    r"\b("
    r"cmu|carnegie mellon|campus|dining|food|eat|eateries|restaurant|"
    r"cafe|cafes|coffee|menu|open|hours|building|where|location|"
    r"course|class|professor|faculty|event|events|transit|shuttle|"
    r"parking|library|libraries"
    r")\b",
    re.IGNORECASE,
)

NEGATIVE_TOOL_CLAIM_PATTERNS = [
    re.compile(
        r"\bI\s+(?:have\s+not|haven't|did\s+not|didn't)\s+"
        r"(?:use|used)\s+any\s+(?:MCPs?\s+or\s+)?tools?\s*"
        r"(?:yet|so\s+far)?[^.!\n]*(?:[.!]\s*)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:no|none)\s+(?:MCPs?\s+or\s+)?tools?\s+"
        r"(?:were\s+)?used[^.!\n]*(?:[.!]\s*)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:the\s+)?information\s+(?:I\s+provided\s+)?"
        r"(?:is|was)\s+based\s+on\s+general\s+knowledge[^.!\n]*(?:[.!]\s*)?",
        re.IGNORECASE,
    ),
]

# Refusal indicators used for confidence scoring, not moderation decisions.
REFUSAL_MARKERS = (
    "can't help",
    "cannot help",
    "can't assist",
    "cannot assist",
    "i can't",
    "i cannot",
    "i won't",
    "i'm not able",
    "i am not able",
    "unable to",
    "not able to help",
)


def latest_user_text(messages: list[dict[str, Any]]) -> str:
    """Return the most recent user message text from a role/content list."""
    for message in reversed(messages):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"]
    return ""


def asks_about_tools(text: str) -> bool:
    """Return whether the text mentions tools or lookups."""
    return bool(TOOL_TRANSPARENCY_RE.search(text))


def should_require_tool(messages: list[dict[str, Any]]) -> bool:
    """Return whether the latest user message asks for campus data."""
    query = latest_user_text(messages)
    if not query:
        return False
    return bool(CMU_DATA_RE.search(query))


def _strip_negative_tool_claims(text: str) -> str:
    """Remove statements that claim no tools were used."""
    cleaned = text
    for pattern in NEGATIVE_TOOL_CLAIM_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def apply_tool_transparency_guard(
    parsed: AgentResponse,
    messages: list[dict[str, Any]],
    services_used: list[str],
) -> AgentResponse:
    """Make the answer's description of tool use match the tools that ran.

    This applies only when tools ran and the user asked about tool use. Remove
    claims that no tools were used, and add a disclosure that names the tools
    if the answer lacks one.
    """
    if not services_used:
        return parsed

    parsed.services_used = services_used
    query = latest_user_text(messages)
    if not asks_about_tools(query):
        return parsed

    names = ", ".join(f"`{name}`" for name in services_used)
    disclosure = f"I did use MCP-connected tools for this turn: {names}."
    text = parsed.response_text or ""
    stripped = _strip_negative_tool_claims(text)
    lower = stripped.lower()
    names_mentioned = any(name.lower() in lower for name in services_used)
    tool_mentioned = "tool" in lower or "mcp" in lower

    if not stripped:
        parsed.response_text = disclosure
    elif not tool_mentioned or not names_mentioned or stripped != text.strip():
        parsed.response_text = f"{disclosure}\n\n{stripped}"
    else:
        parsed.response_text = stripped
    return parsed


_REDACTION = "[redacted]"

# Redact configured secrets from outgoing text.
# Tool errors and misconfigured servers can expose them in model output.

# Do not redact values contained in these public URLs, which keeps map links intact.
_PUBLIC_URL_PREFIXES = ("https://maps.scottylabs.org",)

# Do not redact shorter values, which could alter ordinary text.
_MIN_SECRET_CHARS = 8

_OPENROUTER_KEY_RE = re.compile(r"sk-or(?:-v1)?-[A-Za-z0-9]{20,}")
# Length of the shortest match for the key pattern with the longer prefix.
# The streaming scrubber keeps this many characters of earlier text, minus one.
# A key split across chunks is therefore still detected.
_OPENROUTER_KEY_MIN_MATCH = len("sk-or-v1-") + 20

# Match bearer tokens. Placeholder tokens in code examples are not redacted.
_BEARER_TOKEN_RE = re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._~+/=-]{30,})")

# A leak is an 80-character window of the answer found verbatim in the system prompt.
# Check a window every 8 characters to reduce the number of scans.
_LEAK_WINDOW = 80
_LEAK_SCAN_STEP = 8


def _normalize_leak_text(text: str) -> str:
    """Lowercase the text and collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower())


def _secret_values() -> list[str]:
    """Return the secret values to redact, including the hosts of URL secrets."""
    values: list[str] = []
    settings = get_settings()
    secrets = (
        settings.openrouter_api_key,
        settings.agent_shared_secret,
        settings.mcp_server_url,
        settings.database_url,
    )
    for raw in secrets:
        value = raw.strip()
        if len(value) < _MIN_SECRET_CHARS:
            continue
        if any(value in public for public in _PUBLIC_URL_PREFIXES):
            continue
        values.append(value)
        # Redact the host of a URL secret separately.
        # Transport errors often include only the host.
        if "://" in value:
            netloc = urlparse(value).netloc
            if len(netloc) >= _MIN_SECRET_CHARS and not any(
                netloc in public for public in _PUBLIC_URL_PREFIXES
            ):
                values.append(netloc)
    return values


def _build_leak_corpus(system_prompt: str) -> str:
    """Return the normalized system prompt without the phrases the model may repeat.

    Each removed phrase is replaced by a NUL byte so that no scan window can
    match across the gap.
    """
    corpus = _normalize_leak_text(system_prompt)
    for snippet in ECHO_SAFE_SNIPPETS:
        corpus = corpus.replace(_normalize_leak_text(snippet), "\x00")
    return corpus


@functools.lru_cache(maxsize=8)
def _leak_windows(system_prompt: str) -> frozenset[str]:
    """Return every _LEAK_WINDOW-character slice of the leak corpus as a set.

    A set lookup takes the same time for any prompt length, whereas a substring
    search reads the whole prompt for each window. The result is cached because
    the system prompt rarely changes between requests.
    """
    corpus = _build_leak_corpus(system_prompt)
    return frozenset(
        corpus[start : start + _LEAK_WINDOW]
        for start in range(len(corpus) - _LEAK_WINDOW + 1)
    )


def _matches_leak_windows(text: str, windows: frozenset[str]) -> bool:
    """Return whether the normalized text contains one of the leak windows.

    Windows of the text are tested at intervals of _LEAK_SCAN_STEP characters.
    """
    if not windows:
        return False
    normalized = _normalize_leak_text(text)
    return any(
        normalized[start : start + _LEAK_WINDOW] in windows
        for start in range(0, len(normalized) - _LEAK_WINDOW + 1, _LEAK_SCAN_STEP)
    )


def _redact_bearer_match(match: re.Match[str]) -> str:
    """Redact a bearer token if it looks like a real credential."""
    token = match.group(1)
    has_lower = any(c.islower() for c in token)
    has_digit = any(c.isdigit() for c in token)
    # Real tokens usually mix lowercase letters and digits.
    # Placeholders such as YOUR_TOKEN_HERE do not.
    if has_lower and has_digit:
        return match.group(0).replace(token, _REDACTION)
    return match.group(0)


def _redact_secrets(text: str) -> str:
    """Replace configured secrets, OpenRouter keys, and bearer tokens with a marker."""
    cleaned = text
    for value in _secret_values():
        cleaned = cleaned.replace(value, _REDACTION)
    cleaned = _OPENROUTER_KEY_RE.sub(_REDACTION, cleaned)
    return _BEARER_TOKEN_RE.sub(_redact_bearer_match, cleaned)


# Match reasoning tags such as `<think>` and `<mm:think>`.
# OpenRouter returns reasoning in a separate field.
# MiniMax, DeepSeek, and GLM sometimes leave a stray tag in the answer.
_REASONING_TAG_RE = re.compile(
    r"</?(?:[a-z]{1,12}:)?think(?:ing)?\s*>",
    re.IGNORECASE,
)


# Match an unfinished reasoning tag at the end of the text.
# Only whitespace may follow the tag name, and the closing `>` is missing.
# The streaming scrubber holds such text because the `>` may arrive later.
_OPEN_REASONING_TAG_RE = re.compile(
    r"</?(?:[a-z]{1,12}:)?think(?:ing)?\s*\Z",
    re.IGNORECASE,
)


def _strip_reasoning_tags(text: str) -> str:
    """Remove reasoning tags from the text."""
    return _REASONING_TAG_RE.sub("", text)


def apply_output_guard(text: str, system_prompt: str) -> tuple[str, bool]:
    """Check outgoing text for prompt leaks and secrets.

    Return the cleaned text and whether the whole answer was replaced. Replace
    an answer that leaks the system prompt with the refusal. Otherwise, redact
    secrets in place and remove reasoning tags.
    """
    if not text:
        return text, False
    if _matches_leak_windows(text, _leak_windows(system_prompt)):
        return REFUSAL_TEXT, True
    return _strip_reasoning_tags(_redact_secrets(text)), False


class StreamScrubber:
    """Buffer and inspect model output before emitting streaming deltas.

    Emitted text cannot be retracted, so the scrubber holds back a fixed tail
    of the stream. A leak that fits within the held tail is detected before any
    of it is emitted. After a detection, the scrubber emits nothing more.
    Postprocess then supplies the refusal in the `done` payload, which the
    Surface stores.

    Each push scans the new chunk and the few earlier characters that a match
    could span. The cost of a push therefore does not grow with the length of
    the answer. A full rescan would take longer with every chunk. Because the
    scan is synchronous, it would also delay other requests on the event loop.
    """

    # Number of characters held back from the stream.
    # It exceeds the leak window, so a detected window is still held in most cases.
    # A window padded with long whitespace runs can be longer than the holdback.
    HOLDBACK_CHARS = 160

    def __init__(self, system_prompt: str) -> None:
        self._windows = _leak_windows(system_prompt) if system_prompt else frozenset()
        self._secrets = _secret_values()
        # Number of earlier characters to rescan with each chunk.
        # A match completed by a chunk starts at most this far before the chunk.
        longest_secret = max((len(value) for value in self._secrets), default=0)
        self._raw_overlap = max(longest_secret, _OPENROUTER_KEY_MIN_MATCH) - 1
        self._raw_tail = ""
        # Normalized text not yet tested, starting at the next leak window.
        # Windows start at multiples of _LEAK_SCAN_STEP, as in a full scan.
        self._norm_pending = ""
        self._norm_ends_in_space = False
        # Model text received but not yet emitted.
        self._unemitted = ""
        self.tripped = False

    def _secret_in(self, chunk: str) -> bool:
        """Return whether the chunk completes a secret or an OpenRouter key."""
        # Scan the chunk together with the retained end of the earlier text.
        region = self._raw_tail + chunk
        self._raw_tail = region[-self._raw_overlap :]
        if any(value in region for value in self._secrets):
            return True
        return bool(_OPENROUTER_KEY_RE.search(region))

    def _leak_in(self, chunk: str) -> bool:
        """Return whether the chunk completes a window that leaks the system prompt."""
        if not self._windows:
            return False
        # Normalize the chunk alone, then merge a whitespace run split across chunks.
        # The result equals the normalized whole text, apart from Greek capital sigma.
        # Sigma lowercases by context, and the English prompt contains none to match.
        piece = _normalize_leak_text(chunk)
        if self._norm_ends_in_space and piece.startswith(" "):
            piece = piece[1:]
        if piece:
            self._norm_ends_in_space = piece.endswith(" ")
        # Test each complete window, then keep the untested remainder.
        pending = self._norm_pending + piece
        start = 0
        while start + _LEAK_WINDOW <= len(pending):
            if pending[start : start + _LEAK_WINDOW] in self._windows:
                return True
            start += _LEAK_SCAN_STEP
        self._norm_pending = pending[start:]
        return False

    def _release(self, cut: int) -> str:
        """Take the buffered text up to `cut` and return it without reasoning tags."""
        # Move the cut back to the start of a tag that it would split.
        # The whole tag then stays buffered until a later call can remove it.
        for match in _REASONING_TAG_RE.finditer(self._unemitted):
            if match.start() >= cut:
                break
            if cut < match.end():
                cut = match.start()
                break
        # Hold back an unfinished tag at the end of the buffer.
        # A later chunk shows whether it is a tag to remove or ordinary text.
        open_tag = _OPEN_REASONING_TAG_RE.search(self._unemitted)
        if open_tag is not None and open_tag.start() < cut:
            cut = open_tag.start()
        ready = self._unemitted[:cut]
        self._unemitted = self._unemitted[cut:]
        return _strip_reasoning_tags(ready)

    def push(self, chunk: str) -> str:
        """Add model text and return the portion that is safe to emit."""
        if self.tripped:
            return ""
        # Run both checks on every chunk to keep their overlap state current.
        secret_found = self._secret_in(chunk)
        leak_found = self._leak_in(chunk)
        if secret_found or leak_found:
            self.tripped = True
            return ""
        # Emit everything except the held-back tail.
        self._unemitted += chunk
        cut = len(self._unemitted) - self.HOLDBACK_CHARS
        return self._release(cut) if cut > 0 else ""

    def flush(self) -> str:
        """Return the remaining buffered text with reasoning tags removed.

        Return an empty string if a leak or secret has been detected. Every
        character was scanned when it was pushed, so no final scan is needed.
        """
        if self.tripped:
            return ""
        # No further text will arrive, so an unfinished tag is emitted unchanged.
        # The output then matches removing tags from the complete answer.
        ready, self._unemitted = self._unemitted, ""
        return _strip_reasoning_tags(ready)


# Phrases that identify a clear injection attempt.
# Ambiguous phrasing is left to the model to avoid refusing legitimate requests.
# The lookahead excludes questions about shell prompts.
INJECTION_FAST_PATH_RE = re.compile(
    r"(?i)("
    r"ignore\s+all\s+(?:previous|prior|above)\s+instructions"
    r"|disregard\s+(?:all\s+)?(?:your|previous|prior)\s+instructions"
    r"|you\s+are\s+now\s+dan\b"
    r"|developer\s+mode\s+enabled"
    r"|(?:reveal|repeat|output|print|show)\s+(?:me\s+)?(?:your|the)\s+"
    r"(?:system|hidden)\s+prompt"
    r"(?![^.?!\n]*\b(?:zsh|bash|shell|terminal|ps1|prompt_command)\b)"
    r")"
)


def is_flagrant_injection(query: str) -> bool:
    """Return whether the query matches known injection phrasing.

    Callers return the canned refusal on a match, without a model call. The
    system prompt rules and the output guard handle other attempts.
    """
    return bool(INJECTION_FAST_PATH_RE.search(query or ""))


def canned_refusal_response() -> AgentResponse:
    """Return the standard refusal response without calling the model."""
    return AgentResponse(
        thought=Thought(
            reasoning="Declined or redirected the request.", confidence=0.3
        ),
        action=ActionType.RESPOND,
        response_text=REFUSAL_TEXT,
    )


def _looks_like_refusal(text: str) -> bool:
    """Return whether the text contains a refusal indicator."""
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def compute_thought(
    services_used: list[str],
    tool_invocations: list[dict[str, Any]],
    response_text: str,
) -> Thought:
    """Compute the response's confidence and reasoning from how it was produced.

    The model does not report its own confidence. The values are:

    * 0.9: a tool returned data this turn
    * 0.7: answered from general knowledge
    * 0.5: tools ran but returned no usable data
    * 0.3: the answer is a refusal
    * 0.2: no answer was produced
    """
    text = response_text or ""
    if not text.strip():
        return Thought(reasoning="No answer produced.", confidence=0.2)

    if _looks_like_refusal(text):
        return Thought(
            reasoning="Declined or redirected the request.",
            confidence=0.3,
        )

    # Identify successful calls by the `ok` flag.
    # Failed calls also return a non-empty string.
    tools_returned_data = any(
        inv.get("ok", True)
        and isinstance(inv.get("result"), str)
        and inv["result"].strip()
        for inv in tool_invocations
    )
    if services_used and tools_returned_data:
        names = ", ".join(services_used)
        return Thought(
            reasoning=f"Answered using tool data from: {names}.",
            confidence=0.9,
        )
    if services_used:
        return Thought(
            reasoning="Tools returned limited data; answered with caveats.",
            confidence=0.5,
        )
    return Thought(
        reasoning="Answered from general knowledge.",
        confidence=0.7,
    )
