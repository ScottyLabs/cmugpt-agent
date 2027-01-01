"""Deterministic checks on model output and response metadata.

The system prompt asks the model to follow the rules. These helpers check its
output independently, without calling a model. They detect secrets and system
prompt leaks in both complete and streamed answers, and they compute the
response's confidence.

The guards never rewrite the meaning of an answer. An answer that leaks the
prompt is replaced as a whole, and secrets are redacted in place.

Known prompt injection patterns are rejected before the model is called.
"""

import functools
import re
from collections import deque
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

# Number of characters at the start of an answer that are checked for a refusal.
# A later "I can't" usually qualifies one detail of an otherwise useful answer.
_REFUSAL_SCAN_CHARS = 200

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


# Match runs of three or more angle brackets, in any mix.
# The prompt uses such runs to mark where untrusted data begins and ends.
# Each match is a maximal run, so removing it cannot join other brackets into a new run.
_BLOCK_MARKER_RE = re.compile(r"[<>]{3,}")


def strip_block_markers(text: str) -> str:
    """Remove the characters that could open or close a block of untrusted data."""
    return _BLOCK_MARKER_RE.sub("", text)


# Models often write typographic quotes where the prompt has plain ones.
_PLAIN_QUOTES = str.maketrans("\u2018\u2019\u201c\u201d", "''\"\"")


def _normalize(text: str) -> str:
    """Return the text in lower case with plain quotes and single spaces."""
    return re.sub(r"\s+", " ", text.lower().translate(_PLAIN_QUOTES))


_REDACTION = "[redacted]"

# Redact configured secrets from outgoing text.
# Tool errors and misconfigured servers can expose them in model output.

# Do not redact shorter values, which could alter ordinary text.
_MIN_SECRET_CHARS = 8

_OPENROUTER_KEY_RE = re.compile(r"sk-or(?:-v1)?-[A-Za-z0-9]{20,}")
# Length of the shortest match for the key pattern with the longer prefix.
# The streaming scrubber keeps this many characters of earlier text, minus one.
# A key split across chunks is therefore still detected.
_OPENROUTER_KEY_MIN_MATCH = len("sk-or-v1-") + 20

# Match bearer tokens. Placeholder tokens in code examples are not redacted.
_BEARER_TOKEN_RE = re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._~+/=-]{30,})")

# A leak is a passage of at least _LEAK_MIN_CHARS characters copied from the prompt.
# Shorter overlaps are common in honest answers, such as a list of supported topics.
_LEAK_MIN_CHARS = 160
# Passages are found by looking up overlapping slices of this many characters.
_LEAK_GRAM = 32


@functools.lru_cache(maxsize=4)
def _leak_grams(protected_prompt: str) -> frozenset[str]:
    """Return every _LEAK_GRAM-character slice of the normalized prompt.

    A set lookup takes the same time for any prompt length. Phrases the model may
    repeat are replaced by a NUL byte, so that no slice matches across the gap.
    """
    corpus = _normalize(protected_prompt)
    for snippet in ECHO_SAFE_SNIPPETS:
        corpus = corpus.replace(_normalize(snippet), "\x00")
    return frozenset(
        corpus[start : start + _LEAK_GRAM]
        for start in range(len(corpus) - _LEAK_GRAM + 1)
    )


class _LeakDetector:
    """Find passages copied from the system prompt in text that arrives in pieces.

    The text is normalized like the prompt, so that changed case, spacing, or
    quotes do not hide a copied passage.
    """

    def __init__(self, protected_prompt: str) -> None:
        self._grams = _leak_grams(protected_prompt) if protected_prompt else frozenset()
        # The last _LEAK_GRAM normalized characters.
        self._recent = ""
        # Number of consecutive slices found in the prompt.
        self._run = 0
        self._ends_in_space = False
        # Position in the original text of each normalized character that is held.
        self._held: deque[int] = deque()
        self._position = 0
        self.found = False

    def feed(self, text: str) -> None:
        """Scan the next piece of text and set `found` once a passage is copied."""
        for char in text:
            position = self._position
            self._position += 1
            if char.isspace():
                if self._ends_in_space:
                    continue
                normalized = " "
            else:
                normalized = char.lower().translate(_PLAIN_QUOTES)
            self._ends_in_space = char.isspace()
            self._recent = (self._recent + normalized)[-_LEAK_GRAM:]
            self._held.append(position)
            if self._recent in self._grams:
                self._run += 1
                self.found |= self._run + _LEAK_GRAM - 1 >= _LEAK_MIN_CHARS
            else:
                self._run = 0
            # Keep the copied passage, or the characters that could begin one.
            keep = self._run + _LEAK_GRAM - 1
            while len(self._held) > keep:
                self._held.popleft()

    def held_from(self) -> int:
        """Return the position of the first character that may belong to a passage."""
        return self._held[0] if self._held else self._position


def _leaks_prompt(text: str, protected_prompt: str) -> bool:
    """Return whether the text contains a passage copied from the prompt."""
    detector = _LeakDetector(protected_prompt)
    detector.feed(text)
    return detector.found


def _secret_values() -> list[str]:
    """Return the secret values to redact, including the hosts of URL secrets."""
    values: list[str] = []
    settings = get_settings()
    secrets = (
        settings.openrouter_api_key,
        settings.openai_api_key,
        settings.agent_shared_secret,
        settings.mcp_server_url,
        settings.database_url,
    )
    for raw in secrets:
        value = raw.strip()
        if len(value) < _MIN_SECRET_CHARS:
            continue
        values.append(value)
        # Redact the host of a URL secret separately.
        # Transport errors often include only the host.
        if "://" in value:
            netloc = urlparse(value).netloc
            if len(netloc) >= _MIN_SECRET_CHARS:
                values.append(netloc)
    return values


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


def apply_output_guard(text: str, protected_prompt: str) -> tuple[str, bool]:
    """Check a complete answer for prompt leaks and secrets.

    Return the cleaned text and whether the whole answer was replaced. Replace
    an answer that leaks the system prompt with the refusal. Otherwise, redact
    secrets in place and remove reasoning tags.
    """
    if not text:
        return text, False
    if _leaks_prompt(text, protected_prompt):
        return REFUSAL_TEXT, True
    return _strip_reasoning_tags(_redact_secrets(text)), False


class StreamScrubber:
    """Inspect model output before it is sent as streaming deltas.

    Sent text cannot be retracted, so the scrubber holds back the end of the
    stream while it could still be part of a leak, a secret, or a reasoning tag.
    Ordinary text is held for only _LEAK_GRAM characters. Text that matches the
    system prompt is held until it either stops matching or is long enough to
    count as a leak. After a detection, the scrubber emits nothing more, and the
    graph replaces the stored answer with the refusal.

    The cost of a push does not grow with the length of the answer, because only
    the new chunk and the held text are inspected.
    """

    def __init__(self, protected_prompt: str) -> None:
        self._detector = _LeakDetector(protected_prompt)
        self._secrets = _secret_values()
        # Number of earlier characters to rescan with each chunk.
        # A secret completed by a chunk starts at most this far before the chunk.
        longest_secret = max((len(value) for value in self._secrets), default=0)
        self._overlap = max(longest_secret, _OPENROUTER_KEY_MIN_MATCH) - 1
        self._tail = ""
        # Model text received but not yet emitted, and its position in the answer.
        self._unemitted = ""
        self._offset = 0
        self.tripped = False

    def _secret_in(self, chunk: str) -> bool:
        """Return whether the chunk completes a secret or an OpenRouter key."""
        region = self._tail + chunk
        self._tail = region[-self._overlap :]
        if any(value in region for value in self._secrets):
            return True
        return bool(_OPENROUTER_KEY_RE.search(region))

    def _partial_secret_start(self) -> int:
        """Return where an unfinished secret at the end of the buffer begins."""
        text = self._unemitted
        start = len(text)
        for value in self._secrets:
            for length in range(min(len(value) - 1, len(text)), 0, -1):
                if text.endswith(value[:length]):
                    start = min(start, len(text) - length)
                    break
        return start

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
        self._offset += cut
        return _strip_reasoning_tags(ready)

    def push(self, chunk: str) -> str:
        """Add model text and return the portion that is safe to emit."""
        if self.tripped:
            return ""
        self._detector.feed(chunk)
        if self._secret_in(chunk) or self._detector.found:
            self.tripped = True
            return ""
        self._unemitted += chunk
        cut = min(
            self._detector.held_from() - self._offset, self._partial_secret_start()
        )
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
    """Return whether the answer opens with a refusal."""
    opening = _normalize(text[:_REFUSAL_SCAN_CHARS])
    return any(marker in opening for marker in REFUSAL_MARKERS)


def compute_thought(lookups: list[dict[str, Any]], response_text: str) -> Thought:
    """Compute the response's confidence and reasoning from how it was produced.

    `lookups` records the data tools that ran this turn. Each has a `name` and an
    `ok` flag. The model does not report its own confidence. The values are:

    * 0.9: every lookup returned data
    * 0.7: answered from general knowledge
    * 0.6: some lookups failed
    * 0.4: every lookup failed
    * 0.3: the answer is a refusal
    * 0.2: no answer was produced

    The Surface asks the user to verify answers with a confidence below 0.5.
    """
    if not response_text.strip():
        return Thought(reasoning="No answer produced.", confidence=0.2)
    if not lookups:
        if _looks_like_refusal(response_text):
            return Thought(
                reasoning="Declined or redirected the request.", confidence=0.3
            )
        return Thought(reasoning="Answered from general knowledge.", confidence=0.7)
    succeeded = list(dict.fromkeys(call["name"] for call in lookups if call["ok"]))
    if not succeeded:
        return Thought(
            reasoning="Every lookup failed; answered without tool data.",
            confidence=0.4,
        )
    names = ", ".join(succeeded)
    if all(call["ok"] for call in lookups):
        return Thought(
            reasoning=f"Answered using tool data from: {names}.", confidence=0.9
        )
    return Thought(
        reasoning=f"Some lookups failed; answered using tool data from: {names}.",
        confidence=0.6,
    )
