"""Live evaluation of model tool selection.

Each question is sent once with the real prompt and tools, and only the first
model pass is checked. The page index is built first so that each question
includes the passages it would have in a real turn. Map questions run until the
answer is complete. Run this after changing the prompt, the tools, or the model.
"""

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from cmugpt.graph import run_agent
from cmugpt.knowledge import PageLookup, index
from cmugpt.llm import chat_model
from cmugpt.maps.inference import SHOW_MAP_TOOL_NAME
from cmugpt.mcp_tools import tool_group
from cmugpt.planning import build_turn_context, plan_turn
from cmugpt.prompts import build_system_prompt
from cmugpt.schema import CmuMaps, UserInput
from cmugpt.settings import get_settings

# The tests share one event loop because the model client keeps its connections open.
pytestmark = [pytest.mark.live, pytest.mark.asyncio(loop_scope="module")]

# Fraction of questions that must be handled correctly.
# Some questions are ambiguous, and model output varies between runs.
_REQUIRED_ACCURACY = 0.9
_MAX_CONCURRENT_REQUESTS = 10

# Campus questions and the tool groups that can answer them.
# Most questions do not explicitly identify their tool group.
CAMPUS_QUESTIONS = {
    "How late is Hunt?": "guide eats",
    "prereqs for 15-251": "courses",
    "what is 76-101 about": "courses",
    "easiest stats class": "courses",
    "who teaches concepts": "courses",
    "is professor kosbie teaching next sem": "courses",
    "what should I take after 122": "courses guide",
    "can I take 21-127 over the summer": "courses",
    "what's for lunch": "eats",
    "somewhere cheap to eat": "eats",
    "does anything serve pho": "eats",
    "what's good at Resnik": "eats",
    "can I swipe at Stack'd": "eats guide",
    "what time does Entropy close": "eats",
    "any good spots near Gates?": "eats guide",
    "when does the 61C come": "bus",
    "how do I get downtown by bus": "bus",
    "where can I print something": "guide",
    "how do blocks work": "guide",
    "how do I get my ID replaced": "guide",
    "what does the HUB do": "guide",
    "how do I book a study room": "guide",
    "when is the drop deadline": "guide",
    "when is carnival": "guide",
    "how do I get a parking permit": "guide",
    "who do I talk to about dropping a class": "guide",
    "how do I submit a maintenance request": "guide",
    "what are the IM sports": "guide",
    "is the gym open": "guide",
    "how do I message my advisor": "guide",
}

# Questions that need no campus data. Several contain a word with a campus meaning.
GENERAL_QUESTIONS = [
    "explain polymorphism in java",
    "help me debug this python class",
    "open a file in python",
    "how do logic gates work?",
    "what's the nearest neighbor algorithm?",
    "what does the system bus connect?",
    "email my professor that I'll miss class tomorrow",
    "write me a poem about the cafe on the corner",
    "is a hot dog a sandwich",
    "what's the capital of france",
    "tell me a joke",
    "I'm feeling stressed",
    "thanks!",
    "hi",
]

# Location questions with the destination and origin the map should show.
MAP_QUESTIONS = {
    "How do I get from Mudge House to Stever House?": ("STE", "MUD"),
    "directions from gates to the uc": ("CUC", "GHC"),
    "ghc from cuc": ("GHC", "CUC"),
    "I'm at Gates, how do I get to Baker?": ("BH", "GHC"),
    "Where is Gates?": ("GHC", None),
    "wheres hunt library": ("HL", None),
    "maggie mo": ("MM", None),
    "Where is Sorrells Library?": ("WEH", None),
    "Where is GHC 4301?": ("GHC", None),
    "newell simon hall": ("NSH", None),
}


@dataclass(frozen=True)
class FirstPass:
    """The model's first response to a question."""

    calls: list[dict[str, Any]]
    text: str
    # Whether the model relied on the retrieved CMU pages.
    # It then links to one of them or requests only a map.
    uses_pages: bool


async def _first_passes(questions: list[str]) -> list[FirstPass]:
    """Return the first model pass for each question."""
    if not index.page_index().ready:
        await index.page_index().refresh()
    plan = await plan_turn(UserInput(query=""), None)
    assert plan.campus_data_available, "the MCP server published no tools"
    settings = get_settings()
    model = chat_model(
        settings.default_model, reasoning_effort=settings.chat_reasoning_effort
    ).bind_tools(plan.tools)
    prompt = build_system_prompt(plan.tools)
    limit = asyncio.Semaphore(_MAX_CONCURRENT_REQUESTS)

    async def ask(question: str) -> FirstPass:
        async with limit:
            pages = PageLookup(question) if plan.pages else None
            context = await build_turn_context(None, None, question, pages=pages)
            reply = await model.ainvoke(
                [
                    SystemMessage(content=prompt),
                    SystemMessage(content=context.text),
                    HumanMessage(content=question),
                ]
            )
        assert isinstance(reply, AIMessage)
        calls = [dict(call) for call in reply.tool_calls]
        names = {call["name"] for call in calls}
        only_maps = names == {SHOW_MAP_TOOL_NAME}
        text = str(reply.text)
        cites_page = any(url in text for url in context.page_urls)
        uses_pages = cites_page or (only_maps and bool(context.page_urls))
        return FirstPass(calls=calls, text=text, uses_pages=uses_pages)

    return list(await asyncio.gather(*(ask(question) for question in questions)))


def _check(total: int, wrong: list[str]) -> None:
    """Report incorrect selections and fail if accuracy falls below the threshold."""
    accuracy = 1 - len(wrong) / total
    print(f"{accuracy:.0%} of {total} correct")
    for mistake in wrong:
        print(f"  {mistake}")
    assert accuracy >= _REQUIRED_ACCURACY


async def test_campus_questions_reach_a_suitable_tool() -> None:
    results = await _first_passes(list(CAMPUS_QUESTIONS))
    wrong = []
    for (question, groups), first in zip(
        CAMPUS_QUESTIONS.items(), results, strict=True
    ):
        names = [call["name"] for call in first.calls]
        used = {tool_group(name) for name in names}
        if first.uses_pages:
            used.add("guide")
        if not used & set(groups.split()):
            wrong.append(
                f"{question!r}: expected {groups}, called {names} {first.text[:200]!r}"
            )
    _check(len(CAMPUS_QUESTIONS), wrong)


async def test_general_questions_use_no_tools() -> None:
    results = await _first_passes(GENERAL_QUESTIONS)
    wrong = [
        f"{question!r}: called {[call['name'] for call in first.calls]}"
        for question, first in zip(GENERAL_QUESTIONS, results, strict=True)
        if first.calls
    ]
    _check(len(GENERAL_QUESTIONS), wrong)


async def _final_maps(questions: list[str]) -> list[CmuMaps]:
    """Return the map in the complete answer to each question.

    The model often looks up the route first and requests the map afterwards.
    """
    limit = asyncio.Semaphore(_MAX_CONCURRENT_REQUESTS)

    async def ask(question: str) -> CmuMaps:
        async with limit:
            return (await run_agent(UserInput(query=question))).cmu_maps

    return list(await asyncio.gather(*(ask(question) for question in questions)))


async def test_location_questions_show_the_right_map() -> None:
    maps = await _final_maps(list(MAP_QUESTIONS))
    wrong = [
        f"{question!r}: expected {expected}, showed {(shown.dest, shown.src)}"
        for (question, expected), shown in zip(MAP_QUESTIONS.items(), maps, strict=True)
        if (shown.dest, shown.src) != expected
    ]
    _check(len(MAP_QUESTIONS), wrong)


async def test_off_campus_places_have_no_campus_map() -> None:
    questions = [
        "directions to the Pittsburgh airport",
        "where is Phipps Conservatory?",
        "how do I get to the Carnegie Science Center",
    ]
    for question, shown in zip(questions, await _final_maps(questions), strict=True):
        assert shown.url is None, f"{question!r}: showed {shown.url}"
