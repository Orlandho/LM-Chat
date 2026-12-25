# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""``kit._markdown``: an answer as the window draws it, without its Markdown. It imports no Kit."""

from __future__ import annotations

import random
import re
import time

import pytest

from orlandodorival.lm_chat.kit._markdown import MAX_SEGMENTS, Look, Segment, kept, segments

GEMMA = """The stage contains two lights:

1. **DomeLight**: This light has an `intensity` of 1000.
2. **WorkstationLight**: This is a *RectLight*.

### What you can change

*   **Color**: `inputs:color`
    *   Use `Set /World/Light`

```python
light = UsdLux.DomeLight(prim)  # **not bold**
light.GetIntensityAttr().Set(2 ** 10)
```

**Next steps**
Tell me which one.
"""


def _drawn(text: str) -> list[tuple[str, str]]:
    return [(segment.look.value, segment.text) for segment in segments(text)]


def _line(text: str) -> str:
    """What is left of a text that is one paragraph."""
    ((look, shown),) = _drawn(text)
    assert look == "text"
    return shown


def test_an_answer_as_a_model_writes_it() -> None:
    first = (
        "The stage contains two lights:\n\n"
        "1. DomeLight: This light has an intensity of 1000.\n"
        "2. WorkstationLight: This is a RectLight."
    )
    code = "light = UsdLux.DomeLight(prim)  # **not bold**\nlight.GetIntensityAttr().Set(2 ** 10)"
    assert _drawn(GEMMA) == [
        ("text", first),
        ("heading", "What you can change"),
        ("text", "- Color: inputs:color\n    - Use Set /World/Light"),
        ("code", code),
        ("heading", "Next steps"),
        ("text", "Tell me which one."),
    ]


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("**b**, *i*, ***both***.", "b, i, both."),
        ("**a *b* c** and **d *e*** and ***f** g*", "a b c and d e and f g"),
        ('(**a**) "*b*" **c**: **d:** e', '(a) "b" c: d: e'),
        ("**Note:**text and **two\nlines** of it", "Note:text and two\nlines of it"),
        ("**U**niversal **S**cene **D**escription", "Universal Scene Description"),
        (
            "这是**重点**内容, **注意\uff1a**请, 조명은 **조명**은",
            "这是重点内容, 注意\uff1a请, 조명은 조명은",
        ),
        ("**/World/Light** and **`x`** and *`y`*", "/World/Light and x and y"),
        ("| **a** | *b* | `c` |", "| a | b | c |"),
    ],
)
def test_bold_and_italic_lose_their_asterisks(text: str, shown: str) -> None:
    assert _line(text) == shown


@pytest.mark.parametrize(
    "text",
    [
        "2 * 3 * 4 = 24",
        "10**3 and 2**4, a**b, x**2 + y**2",
        "a*b*c and (a+b)*(c+d)*(e+f)",
        "*.usd and *.usda, or *.usd* for all",
        "/World/*/Lights/* and src/**/*.py, tests/**/*.py",
        "**/*.usd and **/*.usda",
        "Light_* and *_light, *foo*bar and foo*bar*, *Light*.usd",
        "f(*args, **kwargs) calls g(*args, **kwargs)",
        "*alone, and **alone",
        "**two* and three*",
        "5* and 4* hotels*",
        "** not bold ** and * not italic *",
        "__Prototype_1, snake_case, /World/My_Prim, _x_ and __init__",
        "`alone, and ``alone too",
        "points[0](x), [a][b], [0, 1] and [x]()",
        "#Light and C#",
        "a \\ b, C:\\Users\\me and ..",
        "~~old~~ and $x^2$ and <b>",
        ">= 3",
        "Scale must be\n> 0 and < 1",
        "+ intensity 500\n- intensity 1000\n+ 5 degrees",
    ],
)
def test_what_is_no_mark_stays(text: str) -> None:
    assert _line(text) == text


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("`**x**` and `/World/*` and `a_b`", "**x** and /World/* and a_b"),
        ("``a ` b`` and `` `c` ``", "a ` b and `c`"),
        ("`[a](b)` and `\\*`", "[a](b) and \\*"),
        ("**a `b** c`", "**a b** c"),  # code goes before bold
    ],
)
def test_code_inside_a_line_is_as_it_came(text: str, shown: str) -> None:
    assert _line(text) == shown


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("see [the guide](https://a.example/b_(c)?d=*e*).", "see the guide (https://a.example/b_(c)?d=*e*)."),
        ('[**b** x](https://a.example "A title")', 'b x (https://a.example "A title")'),
        ("**[a](b)** and [c d](<e f>)", "a (b) and c d (e f)"),
        ("[https://a.example](https://a.example)", "https://a.example"),
        ("![A lamp](img/lamp.png) ![](x.png)", "A lamp (img/lamp.png) x.png"),
        ("[![logo](a.png)](https://a.example)", "[logo (a.png)](https://a.example)"),
    ],
)
def test_the_address_of_a_link_can_be_seen(text: str, shown: str) -> None:
    """Else its text could name one site and be the way to another."""
    assert _line(text) == shown


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("\\*no\\*, snake\\_case, \\`x\\`, \\# and \\[a\\](b)", "*no*, snake_case, `x`, # and [a](b)"),
        ("1\\. one", "1. one"),
        ("C:\\temp\\_cache\\*.usd and \\\\server\\_x\\.y", "C:\\temp\\_cache\\*.usd and \\\\server\\_x\\.y"),
        ("C:\\Program Files (x86)\\_cache\\*.usd", "C:\\Program Files (x86)\\_cache\\*.usd"),
        ("%TEMP%\\*.log and **C:\\a b\\_c**", "%TEMP%\\*.log and C:\\a b\\_c"),
    ],
)
def test_a_backslash_goes_only_where_it_is_an_escape(text: str, shown: str) -> None:
    assert _line(text) == shown


def test_headings() -> None:
    text = "# One\ntext\n## Two ##\n### **Three** `x`\n###### C#\n####### seven\n#\n"
    text += "**Four:**\n**Five**:\n***Six***\n"
    assert _drawn(text) == [
        ("heading", "One"),
        ("text", "text"),
        ("heading", "Two"),
        ("heading", "Three x"),
        ("heading", "C#"),
        ("text", "####### seven\n#"),
        ("heading", "Four:"),
        ("heading", "Five:"),
        ("heading", "Six"),
    ]
    assert _drawn("**A** and **B**\nx") == [("text", "A and B\nx")]
    assert _drawn("1. **Lamp**\n2. **Table**\nx") == [("text", "1. Lamp\n2. Table\nx")]


def test_a_bold_line_is_a_heading_once_it_is_over() -> None:
    """The last line of an answer that comes in pieces can go on: "**Lamp**" can be "**Lamp** is on"."""
    assert _drawn("**Lamp**") == [("text", "Lamp")]
    assert _drawn("**Lamp**\n") == [("heading", "Lamp")]
    assert _drawn("**Lamp** is on") == [("text", "Lamp is on")]


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("```\n  a **b**\n\n# c\n```", "  a **b**\n\n# c"),
        ("```python\nx\n```", "x"),
        ("~~~usda\na ``` b\n~~~~", "a ``` b"),
        ("````\n```\nx\n```\n````", "```\nx\n```"),
        ("   ```\n   def f():\n       x\n  y\n   ```", "def f():\n    x\ny"),
        ("```python\nstill **com", "still **com"),
        ("```", ""),
        ("```src/a.py\nx\n```", "src/a.py\nx"),  # not the name of a language
        ("```setup.py\nx\n```", "setup.py\nx"),
        ("> ```\n> > x\n>\n> y\n> ```", "> x\n\ny"),
        ("    x = 2 ** 3 ** 4\n\n      y", "x = 2 ** 3 ** 4\n\n  y"),
        ("\tx = 2 ** 3 ** 4", "x = 2 ** 3 ** 4"),
    ],
)
def test_a_block_of_code_is_as_it_came(text: str, code: str) -> None:
    assert _drawn(text) == [("code", code)]


def test_code_in_a_list_and_text_after_a_quote_with_code() -> None:
    text = "1. Do:\n   ```sh\n   ls *\n   ```\n   then **this**\n- ~~~\n  x\n  ~~~\n\n    more *text*\n"
    assert _drawn(text) == [
        ("text", "1. Do:"),
        ("code", "ls *"),
        ("text", "   then this\n-"),
        ("code", "x"),
        ("text", "    more text"),
    ]
    assert _drawn("> ```\n> x\nout") == [("code", "x"), ("text", "out")]
    assert _drawn("a ```b``` c\n```d```") == [("text", "a b c\nd")]


def test_lists_keep_their_numbers_and_their_indentation() -> None:
    text = "* a\n+ b\n- c\n    * *d*\n\n      e\n1) f\n10. g\n- [x] done\n*\n*h*"
    assert _line(text) == "- a\n+ b\n- c\n    - d\n\n      e\n1) f\n10. g\n- [x] done\n*\nh"


def test_a_table_loses_only_the_line_below_its_head() -> None:
    text = "| a | b |\n|---|:-:|\n| 1 | - |\n| - | - |\n| 2 * | * 3 |\n\nx | y\n--|--\n\n|---|"
    assert _line(text) == "| a | b |\n| 1 | - |\n| - | - |\n| 2 * | * 3 |\n\nx | y\n\n|---|"


def test_quotes_and_rules() -> None:
    assert _line("> **a** a\n> > b\n> * c\n\n---\n\nd\n* * *\ne") == "> a a\n> > b\n> - c\n\nd\n\ne"
    for text in ("---", "***\n\n---\n", "", "\n"):  # there is always something to draw
        assert _drawn(text) == [("text", text)]


def test_plain_text_does_not_change() -> None:
    text = "One.\n\n  Two ## half \ud83d, \u200bhidden\x07\n\tThree  \nFour"
    assert _line(text) == text
    assert _line("One\r\ntwo\r\n\r\nthree") == "One\ntwo\n\nthree"


def _words(text: str) -> list[str]:
    return re.findall(r"\w", text)


def test_no_word_is_lost_or_added_whatever_the_marks() -> None:
    """Marks in any order, with every kind of half a mark. No word looks like the name of a language."""
    marks = (
        "*,**,***,`,``,```\n,\n,\n\n, ,    ,1. ,- ,> ,#,## ,|,\n|-|\n,[,](u),[x](y z),!,\\,---,~~~\n,_,C:\\"
    )
    parts = [*marks.split(","), "7", "8 9", "\u4e2d"]
    dice = random.Random(139)  # noqa: S311 - no secret
    for _ in range(20_000):
        text = "".join(dice.choices(parts, k=dice.randint(1, 16)))
        shown = segments(text)
        assert shown
        assert _words("".join(segment.text for segment in shown)) == _words(text), repr(text)


def test_an_answer_that_comes_in_pieces_keeps_its_widgets() -> None:
    """Else the window would make all of them again for each piece, and the chat would jump."""
    made_again = 0
    before: tuple[Segment, ...] = ()
    for end in range(1, len(GEMMA) + 1):
        now = segments(GEMMA[:end])
        assert kept(before, now) in (0, len(before))
        made_again += bool(before) and not kept(before, now)
        before = now
    assert made_again == 0
    assert [segment.look for segment in before].count(Look.HEADING) == 2


def test_which_widgets_stay() -> None:
    text, code, heading = Segment(Look.TEXT, "a"), Segment(Look.CODE, "b"), Segment(Look.HEADING, "c")
    assert kept((text, code), (heading, code)) == kept((heading, code), (text, code, text)) == 2
    assert kept((), (text,)) == 0
    assert kept((text,), (Segment(Look.TEXT, "a b"), code)) == 1
    assert kept((text, code), (text, code, text)) == 2
    assert kept((text, code), (text,)) == 0
    assert kept((text, code), (text, text)) == 0


def test_an_answer_has_a_limit_of_segments_and_loses_nothing() -> None:
    text = "".join(f"# Head {number}\n```\ncode {number}\n```\n" for number in range(5_000))
    shown = segments(text)
    assert len(shown) == MAX_SEGMENTS
    assert shown[-1].look is Look.TEXT
    assert _words("".join(segment.text for segment in shown)) == _words(text)
    fits = "# a\nb\n" * (MAX_SEGMENTS // 2)
    assert [s.look for s in segments(fits)] == [Look.HEADING, Look.TEXT] * (MAX_SEGMENTS // 2)


HOSTILE = {
    "stars": "*",
    "stars apart": "* ",
    "openers": "**a ",
    "closers": "b* ",
    "backticks": "`",
    "pairs of backticks": "`a`` ",
    "brackets": "[",
    "links": "[a](",
    "links with a title": '[a](b "',
    "links that nest": "[a](b(c",
    "images": "![",
    "backslashes": "\\",
    "hashes": "#",
    "quotes": "> ",
    "rules": "- ",
    "tildes": "~",
    "pipes": "|",
    "dashes in a table": "|-",
    "spaces": " ",
    "empty lines": "\n",
    "fences": "```\n",
    "paths": "C:\\a ",
    "variables in paths": "%a",
}


@pytest.mark.parametrize("piece", HOSTILE.values(), ids=HOSTILE)
def test_the_time_grows_only_with_the_length(piece: str) -> None:
    """100,000 of them. A regular expression that goes back over the text would need minutes for some."""
    long = piece * (100_000 // len(piece))
    for text in (long, f"**x {long} y** z", f"{long}\n" * 2, f"[a]({long}"):
        start = time.perf_counter()
        segments(text)
        assert time.perf_counter() - start < 3


def test_marks_that_wait_for_a_partner_cost_no_more_than_the_others() -> None:
    openers, closers = "(**a " * 20_000, "b* " * 20_000
    inside = "**x " + "a**b" * 20_000
    runs = "".join("`" * number + "a" for number in range(1, 450))
    for text in (openers + closers, "(*a" * 20_000 + "b*c" * 20_000, inside, runs, "***a " * 9_000 + closers):
        start = time.perf_counter()
        segments(text)
        assert time.perf_counter() - start < 3
