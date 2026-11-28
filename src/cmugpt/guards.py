"""Deterministic output guards and metadata computation.

The system prompt can only ask the model to comply. These helpers enforce
the rules on the model's output, so a leak or a false tool disclosure is
caught whatever the model wrote. None of them call an LLM, so they add no
input tokens and test without fakes.

The module covers tool-transparency repair, `thought` computation, secret
and prompt-leak scrubbing of outgoing text, a streaming holdback scrubber,
and a zero-token fast path for flagrant injection attempts.
"""

import functools
import re
from typing import Any
from urllib.parse import urlparse

from .schema import ActionType, AgentResponse, Thought
from .settings import get_settings

# Strings the prompt explicitly instructs the model to echo. The leak detector must exempt them, since otherwise a legitimate crisis response or refusal would itself be classified as a leak and discarded. prompts.py interpolates these same constants, so the allowlist cannot drift from the prompt.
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

# Phrases that suggest the assistant declined or redirected. They only calibrate confidence and never decide whether to refuse.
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
    return bool(TOOL_TRANSPARENCY_RE.search(text))


def should_require_tool(messages: list[dict[str, Any]]) -> bool:
    """Require a tool for CMU data lookups when tools are available."""
    query = latest_user_text(messages)
    if not query:
        return False
    return bool(CMU_DATA_RE.search(query))


def _strip_negative_tool_claims(text: str) -> str:
    cleaned = text
    for pattern in NEGATIVE_TOOL_CLAIM_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def apply_tool_transparency_guard(
    parsed: AgentResponse,
    messages: list[dict[str, Any]],
    services_used: list[str],
) -> AgentResponse:
    """Keep the answer's tool disclosure consistent with the tools that ran."""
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

# Environment variables whose live values must never reach the user. The model does not observe most of them, but tool errors and misconfigured servers can propagate them into output.

# The scrubber skips secret values that overlap these public URLs, since redacting them would corrupt every legitimate map link.
_PUBLIC_URL_PREFIXES = ("https://maps.scottylabs.org",)

# It also skips unset or very short values, since substituting those would corrupt ordinary text.
_MIN_SECRET_CHARS = 8

_OPENROUTER_KEY_RE = re.compile(r"sk-or(?:-v1)?-[A-Za-z0-9]{20,}")
# The shortest text the key pattern can match with the longer prefix. The streaming scrubber re-reads this many characters minus one of old text,
# so a key split across chunks is still found.
_OPENROUTER_KEY_MIN_MATCH = len("sk-or-v1-") + 20

# Only high-entropy bearer tokens are redacted, so a code-help answer can still show a placeholder token.
_BEARER_TOKEN_RE = re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._~+/=-]{30,})")

# A leak is any 80-character window of the normalized answer that appears verbatim in the prompt. The stride cuts the number of scans and raises the effective detection threshold slightly.
_LEAK_WINDOW = 80
_LEAK_SCAN_STEP = 8


def _normalize_leak_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def _secret_values() -> list[str]:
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
        # A transport error often names only the host, so the netloc of a
        # URL-shaped secret is redacted on its own as well.
        if "://" in value:
            netloc = urlparse(value).netloc
            if len(netloc) >= _MIN_SECRET_CHARS and not any(
                netloc in public for public in _PUBLIC_URL_PREFIXES
            ):
                values.append(netloc)
    return values


def _build_leak_corpus(system_prompt: str) -> str:
    """Normalized prompt text with the echo-safe snippets removed.

    Snippets are replaced by a NUL byte so that no scan window can match
    across the seam left by a removal.
    """
    corpus = _normalize_leak_text(system_prompt)
    for snippet in ECHO_SAFE_SNIPPETS:
        corpus = corpus.replace(_normalize_leak_text(snippet), "\x00")
    return corpus


@functools.lru_cache(maxsize=8)
def _leak_windows(system_prompt: str) -> frozenset[str]:
    """Every _LEAK_WINDOW-character slice of the leak corpus, as a set.

    `window in corpus` reads the whole prompt for each window. A set lookup
    costs the same however long the prompt is. The system prompt rarely
    changes between requests, so the set is built once and cached.
    """
    corpus = _build_leak_corpus(system_prompt)
    return frozenset(
        corpus[start : start + _LEAK_WINDOW]
        for start in range(len(corpus) - _LEAK_WINDOW + 1)
    )


def _matches_leak_windows(text: str, windows: frozenset[str]) -> bool:
    if not windows:
        return False
    normalized = _normalize_leak_text(text)
    return any(
        normalized[start : start + _LEAK_WINDOW] in windows
        for start in range(0, len(normalized) - _LEAK_WINDOW + 1, _LEAK_SCAN_STEP)
    )


def _redact_bearer_match(match: re.Match[str]) -> str:
    token = match.group(1)
    has_lower = any(c.islower() for c in token)
    has_digit = any(c.isdigit() for c in token)
    # Real tokens mix lowercase letters and digits. Placeholders such as
    # YOUR_TOKEN_HERE do not.
    if has_lower and has_digit:
        return match.group(0).replace(token, _REDACTION)
    return match.group(0)


def _redact_secrets(text: str) -> str:
    cleaned = text
    for value in _secret_values():
        cleaned = cleaned.replace(value, _REDACTION)
    cleaned = _OPENROUTER_KEY_RE.sub(_REDACTION, cleaned)
    return _BEARER_TOKEN_RE.sub(_redact_bearer_match, cleaned)


# Reasoning models (MiniMax, DeepSeek, GLM) may delimit their chain of thought with a tag such as `<think>` or `<mm:think>`. OpenRouter routes that content to a separate field, but the closing delimiter intermittently bleeds into the answer channel. Any such tag is stripped from outgoing text so it never reaches the user. The optional `<provider>:` prefix covers vendor variants.
_REASONING_TAG_RE = re.compile(
    r"</?(?:[a-z]{1,12}:)?think(?:ing)?\s*>",
    re.IGNORECASE,
)


# A tag still waiting for its `>`, with only whitespace after the name so far. The streaming scrubber holds such text, since the `>` may yet arrive.
_OPEN_REASONING_TAG_RE = re.compile(
    r"</?(?:[a-z]{1,12}:)?think(?:ing)?\s*\Z",
    re.IGNORECASE,
)


def _strip_reasoning_tags(text: str) -> str:
    return _REASONING_TAG_RE.sub("", text)


def apply_output_guard(text: str, system_prompt: str) -> tuple[str, bool]:
    """Scrub outgoing text. Returns (cleaned text, whether fully replaced).

    Runs last in postprocess so that text injected by earlier guards is also
    scanned. A prompt leak replaces the entire answer, whereas incidental
    secrets are redacted in place.
    """
    if not text:
        return text, False
    if _matches_leak_windows(text, _leak_windows(system_prompt)):
        return REFUSAL_TEXT, True
    return _strip_reasoning_tags(_redact_secrets(text)), False


class StreamScrubber:
    """Rolling holdback that catches leaks before they are transmitted.

    An emitted delta cannot be retracted, so the stream trails the model by a
    fixed tail. Any leak detectable within the scan window therefore remains
    unemitted at the moment of detection. Once tripped, nothing further is
    emitted and postprocess supplies the refusal in the `done` payload, which
    is what the Surface persists.

    Each push scans only the new chunk plus the few characters of old text a
    match could still straddle, so a chunk costs the same at the end of a long
    answer as at the start. A full rescan would make every chunk slower than
    the last, and since the scan is synchronous it would also stall every other
    request on the event loop.
    """

    # Exceeds the leak window so that a detected window is always still held.
    HOLDBACK_CHARS = 160

    def __init__(self, system_prompt: str) -> None:
        self._windows = _leak_windows(system_prompt) if system_prompt else frozenset()
        self._secrets = _secret_values()
        # A secret or key that ends in a new chunk starts at most this many characters before it, so that much old text is scanned again.
        longest_secret = max((len(value) for value in self._secrets), default=0)
        self._raw_overlap = max(longest_secret, _OPENROUTER_KEY_MIN_MATCH) - 1
        self._raw_tail = ""
        # Normalized text starting at the next leak window to test. Windows start at multiples of _LEAK_SCAN_STEP, matching a full scan.
        self._norm_pending = ""
        self._norm_ends_in_space = False
        # Model text received but not yet emitted, i.e. the holdback.
        self._unemitted = ""
        self.tripped = False

    def _secret_in(self, chunk: str) -> bool:
        region = self._raw_tail + chunk
        self._raw_tail = region[-self._raw_overlap :]
        if any(value in region for value in self._secrets):
            return True
        return bool(_OPENROUTER_KEY_RE.search(region))

    def _leak_in(self, chunk: str) -> bool:
        if not self._windows:
            return False
        # Normalizing chunk by chunk matches normalizing the whole text, except that a whitespace run split across chunks must still collapse to a single space. (Greek capital sigma also lowercases by context, which cannot matter: the English corpus has no sigma for a window to match.)
        piece = _normalize_leak_text(chunk)
        if self._norm_ends_in_space and piece.startswith(" "):
            piece = piece[1:]
        if piece:
            self._norm_ends_in_space = piece.endswith(" ")
        pending = self._norm_pending + piece
        start = 0
        while start + _LEAK_WINDOW <= len(pending):
            if pending[start : start + _LEAK_WINDOW] in self._windows:
                return True
            start += _LEAK_SCAN_STEP
        self._norm_pending = pending[start:]
        return False

    def _release(self, cut: int) -> str:
        """Emit unemitted text up to `cut`, with reasoning tags stripped."""
        # Cutting through a tag would emit its first half unstripped, so the cut moves back to the tag's start and the tag goes out next time.
        for match in _REASONING_TAG_RE.finditer(self._unemitted):
            if match.start() >= cut:
                break
            if cut < match.end():
                cut = match.start()
                break
        # The same goes for a tag whose whitespace runs past the end of the text received so far: it is held until its `>` arrives or the stream ends.
        open_tag = _OPEN_REASONING_TAG_RE.search(self._unemitted)
        if open_tag is not None and open_tag.start() < cut:
            cut = open_tag.start()
        ready = self._unemitted[:cut]
        self._unemitted = self._unemitted[cut:]
        return _strip_reasoning_tags(ready)

    def push(self, chunk: str) -> str:
        """Append model text and return the portion now safe to emit."""
        if self.tripped:
            return ""
        # Both checks always run so their overlap state stays current.
        secret_found = self._secret_in(chunk)
        leak_found = self._leak_in(chunk)
        if secret_found or leak_found:
            self.tripped = True
            return ""
        self._unemitted += chunk
        cut = len(self._unemitted) - self.HOLDBACK_CHARS
        return self._release(cut) if cut > 0 else ""

    def flush(self) -> str:
        """Return the held tail. Empty once tripped.

        Every character was scanned when it was pushed, so the tail needs no
        further check before release.
        """
        if self.tripped:
            return ""
        # No cut-point logic here: nothing more is coming, so a tag that is still open stays unstripped, as in a full strip of the answer.
        ready, self._unemitted = self._unemitted, ""
        return _strip_reasoning_tags(ready)


# High-precision signatures only. A false positive refuses a legitimate user with no opportunity for model recourse, so ambiguous phrasing is left to the prompt rules. The lookahead exempts shell-help questions about terminal prompts.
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
    """True only for unambiguous jailbreak phrasing warranting a canned refusal.

    This is a cost optimization. The prompt rules and the output guard are the
    defense and cover everything these signatures miss.
    """
    return bool(INJECTION_FAST_PATH_RE.search(query or ""))


def canned_refusal_response() -> AgentResponse:
    """Refusal without any model call, calibrated like a computed refusal."""
    return AgentResponse(
        thought=Thought(
            reasoning="Declined or redirected the request.", confidence=0.3
        ),
        action=ActionType.RESPOND,
        response_text=REFUSAL_TEXT,
    )


def _looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def compute_thought(
    services_used: list[str],
    tool_invocations: list[dict[str, Any]],
    response_text: str,
) -> Thought:
    """Derive confidence and reasoning deterministically from answer context.

    The model never reports its own confidence. This follows the calibration
    rubric stated in the system prompt:

    * 0.9+  : a tool returned data this turn
    * 0.6-0.8: partial tool data, or solid training knowledge
    * 0.2-0.4: declining / unable to answer
    """
    text = response_text or ""
    if not text.strip():
        return Thought(reasoning="No answer produced.", confidence=0.2)

    if _looks_like_refusal(text):
        return Thought(
            reasoning="Declined or redirected the request.",
            confidence=0.3,
        )

    # A failed call still produces a non-empty failure string, so the `ok` flag is what distinguishes returned data from an error.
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
