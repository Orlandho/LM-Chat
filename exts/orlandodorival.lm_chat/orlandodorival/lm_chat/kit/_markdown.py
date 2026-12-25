# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""An answer of the model without its Markdown, as the window draws it. No Kit import: pytest covers it.

A ``ui.Label`` has one look for all of its text, so there is no bold inside a line. ``segments`` takes the
marks away and gives what is left in pieces, each with one ``Look``: paragraphs, headings and code. Only the
window needs it: "Copy", the export, the saved chat and the model have the answer as it came (LMCHAT-139).

It reads the Markdown that chat models write, and not all that there is:
    - No word is lost, and none is added. A link keeps its address, a table its cells and a list its numbers.
      What is dropped are the marks, the name of the language of a block of code, the line below the head of
      a table, and ``---``. ``+`` and ``>`` stay, because they can also be a sign: ``> 0``.
    - Code is as it came, without the indentation of its fence.
    - Underscores are never marks: they are in the names of prims and of files.
    - An asterisk is a mark only with a partner, and only at the edge of words, as CommonMark says. Here it is
      stricter, because answers about scenes have patterns and sums: ``*.usd*``, ``/World/*/Lights/*`` and
      ``10**3`` stay. ``*Light*`` could be a pattern too, and is read as a mark.
    - A line that is all bold is a heading once another line follows. The last one can still go on.

An answer that is still coming is read again with each piece, so the time grows with the length of the text,
and with nothing else: no regular expression here can go back over the same text for each mark in it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

MAX_SEGMENTS = 40
"""How many pieces an answer has at most. The last one takes the rest, because each needs widgets."""


class Look(StrEnum):
    """How a segment is drawn."""

    TEXT = "text"
    """Paragraphs, lists and tables."""
    HEADING = "heading"
    CODE = "code"


@dataclass(frozen=True, slots=True)
class Segment:
    """A piece of an answer. ``text`` may not be ``displayable``."""

    look: Look
    text: str


def segments(text: str) -> tuple[Segment, ...]:
    """What the window draws of the answer ``text``, from top to bottom: one segment at least."""
    found = _Reader().read(text) or [Segment(Look.TEXT, text)]
    if len(found) > MAX_SEGMENTS:
        rest = "\n\n".join(segment.text for segment in found[MAX_SEGMENTS - 1 :])
        found[MAX_SEGMENTS - 1 :] = [Segment(Look.TEXT, rest)]
    return tuple(found)


def kept(before: Sequence[Segment], now: Sequence[Segment]) -> int:
    """How many of the widgets of ``before`` can show ``now``: all of them, or none.

    An omni.ui container can be emptied, but not lose one widget. So where code came or went, or if there is
    one too many, all of them are made again. A heading and a text are the same label with another style.
    """
    was, is_code = (
        [segment.look is Look.CODE for segment in found] for found in (before, now[: len(before)])
    )
    return len(before) if was == is_code else 0


# --- lines ------------------------------------------------------------------------------

_FENCE = re.compile(r"([ \t]*)(`{3,}(?=[^`]*$)|~{3,})(.*)")
_LANGUAGE = re.compile(r"(?:[A-Za-z][\w+#-]*)?")
_QUOTE = re.compile(r"(?:[ \t]*>(?!=) ?)+")
_ONE_QUOTE = re.compile(r"[ \t]*> ?")
_ITEM = re.compile(r"([ \t]*)([*+-]|\d{1,9}[.)])([ \t]+)(.*)")
_BOLD_LINE = re.compile(r"(\*{2,3})([^*\s](?:[^*]*[^*\s\\])?)\1(:?)")
_INDENTED = ("    ", "\t")
_MAX_LEVEL = 6
_SHORTEST_RULE = 3


@dataclass(frozen=True, slots=True)
class _Fence:
    """The fence of the code that is open: its mark, its indentation, and in how many quotes it is."""

    mark: str
    indent: int
    depth: int


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _is_rule(line: str, *, is_last: bool) -> bool:
    """Whether ``line`` is ``---`` or ``* * *``, which only separates. The last one can become ``* **a**``."""
    marks = "".join(line.split())
    signs = "-" if is_last else "-*"
    return len(marks) >= _SHORTEST_RULE and marks[0] in signs and marks == marks[0] * len(marks)


def _title(line: str) -> str:
    """The text of a heading with ``#``, or nothing."""
    line = line.strip()
    title = line.lstrip("#")
    if not 1 <= len(line) - len(title) <= _MAX_LEVEL or not title[:1].isspace():
        return ""
    title = title.strip()
    closed = title.rstrip("#")  # "## Lights ##", and not "# C#"
    return title if closed and not closed[-1].isspace() else closed.rstrip()


class _Reader:
    """Reads an answer from its first line to its last."""

    def __init__(self) -> None:
        self._found: list[Segment] = []
        self._lines: list[str] = []  # of the text that is open, without marks
        self._unit: list[str] = []  # what follows them and is read as one, as a mark can end on another line
        self._code: list[str] = []
        self._fence: _Fence | None = None
        self._is_indented = False  # in code without a fence
        self._in_list = False
        self._in_table = False

    def read(self, text: str) -> list[Segment]:
        """The segments of ``text``. None if it has nothing but marks."""
        lines = text.replace("\r\n", "\n").split("\n")
        last = len(lines) - 1
        if not lines[last]:
            lines.pop()
        for number, line in enumerate(lines):
            self._read_line(line, is_last=number == last)
        self._end_code()
        self._end_text()
        return self._found

    def _read_line(self, line: str, *, is_last: bool) -> None:
        if self._fence is not None and self._is_code(line, self._fence):
            return
        depth, signs = 0, ""
        if quote := _QUOTE.match(line):
            depth, signs = quote[0].count(">"), quote[0].lstrip()
            line = line[: _indent_of(line)] + line[quote.end() :]
        if not line.strip():
            self._read_blank()
        elif self._is_indented_code(line):
            self._code.append(line[1:] if line[0] == "\t" else line[4:])
        else:
            self._end_code()
            self._read_text(line, depth, signs, is_last=is_last)

    def _read_text(self, line: str, depth: int, signs: str, *, is_last: bool) -> None:
        """Read a line that is not code. ``signs`` are those of the ``depth`` quotes that it is in."""
        if fence := _FENCE.fullmatch(line):
            self._end_text()
            self._open_fence(fence, 0, depth)
        elif _is_rule(line, is_last=is_last):
            self._read_blank()
        elif title := self._heading(line, is_last=is_last):
            self._end_text()
            self._found.append(Segment(Look.HEADING, _without_marks(title)))
        elif self._is_below_a_head(line):
            self._end_unit()
            self._in_table = True
        elif item := _ITEM.fullmatch(line):
            self._read_item(item, depth, signs)
        else:
            if self._in_table and "|" in line:
                self._end_unit()  # no mark goes from one row to the next
            elif not self._unit and not line[0].isspace():
                self._in_list = False
            start = _indent_of(line)
            self._unit.append(line[:start] + signs + line[start:])

    def _read_blank(self) -> None:
        if self._is_indented:
            self._code.append("")
            return
        self._end_unit()
        self._in_table = False
        if self._lines and self._lines[-1]:
            self._lines.append("")

    def _heading(self, line: str, *, is_last: bool) -> str:
        if self._in_list or not line.startswith(_INDENTED):
            title = _title(line)
            if title:
                return title
        bold = None if is_last or line[0].isspace() else _BOLD_LINE.fullmatch(line.rstrip())
        return "" if bold is None else bold[2] + bold[3]

    def _read_item(self, item: re.Match[str], depth: int, signs: str) -> None:
        self._end_unit()
        self._in_list, self._in_table = True, False
        indent, mark, space, rest = item.groups()
        lead = f"{indent}{signs}- " if mark == "*" else f"{indent}{signs}{mark}{space}"
        if fence := _FENCE.fullmatch(rest):
            self._lines.append(lead.rstrip())
            self._end_text()
            self._open_fence(fence, item.start(4), depth)
        else:
            self._unit.append(lead + rest)

    def _is_below_a_head(self, line: str) -> bool:
        """Whether ``line`` is the ``|---|---|`` below the first row of a table."""
        has_head = not self._in_table and bool(self._unit) and "|" in self._unit[-1]
        return has_head and "|" in line and "-" in line and not line.strip("|-: \t")

    # Code

    def _open_fence(self, fence: re.Match[str], start: int, depth: int) -> None:
        info = fence[3].strip()
        self._fence = _Fence(fence[2], start + len(fence[1]), depth)
        if not _LANGUAGE.fullmatch(info):
            self._code.append(info)  # the name of a file, or code that begins there

    def _is_code(self, line: str, fence: _Fence) -> bool:
        """Read ``line`` as one of the block of code that is open. False if it is not: its quote is over."""
        start = 0
        for _ in range(fence.depth):
            quote = _ONE_QUOTE.match(line, start)
            if quote is None:
                self._end_code()
                return False
            start = quote.end()
        line = line[start:]
        indent, mark = _indent_of(line), line.strip()
        ends = len(mark) >= len(fence.mark) and not mark.strip(fence.mark[0])
        if ends and indent <= fence.indent + 3:
            self._end_code()
        else:
            self._code.append(line[min(indent, fence.indent) :])
        return True

    def _is_indented_code(self, line: str) -> bool:
        """Code can be marked by its indentation only, after an empty line. In a list, that means its text."""
        if self._is_indented or not line.startswith(_INDENTED):
            return self._is_indented and line.startswith(_INDENTED)
        follows_text = bool(self._unit) or bool(self._lines and self._lines[-1])
        if self._in_list or follows_text or line.lstrip()[0] in "*+-0123456789":
            return False
        self._end_text()
        self._is_indented = True
        return True

    def _end_code(self) -> None:
        if self._fence is not None or self._is_indented:
            code = "\n".join(self._code)
            self._found.append(Segment(Look.CODE, code.rstrip("\n") if self._is_indented else code))
        self._code, self._fence, self._is_indented = [], None, False

    # Text

    def _end_unit(self) -> None:
        if self._unit:
            self._lines.append(_without_marks("\n".join(self._unit)))
            self._unit = []

    def _end_text(self) -> None:
        self._end_unit()
        text = "\n".join(self._lines).strip("\n")
        if text:
            self._found.append(Segment(Look.TEXT, text))
        self._lines, self._in_table = [], False


# --- marks inside a line -------------------------------------------------------------------

_MARK = re.compile(
    # A path of Windows: its backslashes are no escapes.
    r"(?P<path>(?<![\w/\\])(?:[A-Za-z]:\\|%\w+%\\|\\\\(?=[^\W_]))"
    r"(?:[^\s*`\[\]]| (?=[^\n*`\[\]\\/]{1,40}\\))*)"
    r"|(?P<escape>\\[\\`*_{}\[\]()#+\-!|<>~$&]|(?<=\d)\\\.)"
    r"|(?P<code>`+)|(?P<stars>\*+)|(?P<open>!?\[)|(?P<close>\])"
)
_LINK = re.compile(
    r"\[(?P<label>[^\[\]\n]*)\]"
    r"\((?P<address><[^<>\n]+>|(?:[^()\s<>]|\([^()\s]*\))+(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'))?)[ \t]*\)"
)
_TICKS = re.compile("`+")

_FIRST_UNSPACED = "\u0e00"
"""From here on in Unicode are Thai, Chinese, Japanese and Korean, which have no space around a bold word."""
_ENDS = ")]}/\\_"
"""After one of these no mark begins: it is a sum, a path or a name."""
_ENDS_ITALIC = _ENDS + ".%=+&^$#@~<`"
_IN_A_PATTERN = "./\\_-"
"""Next to one of these, one asterisk is part of a pattern, as in ``*.usd`` or ``Light_*``."""
_BOLD_ITALIC = 3
"""The asterisks of two marks that begin or end together. More than these are no mark."""


@dataclass(frozen=True, slots=True)
class _Opener:
    """Asterisks that wait for a partner. ``index`` is their piece, and ``breaks`` see ``_Marks``."""

    index: int
    count: int
    breaks: int


@dataclass(frozen=True, slots=True)
class _Link:
    """A link whose text is being read: the piece of its bracket, its address, and where it ends."""

    index: int
    address: str
    end: int


def _without_marks(text: str) -> str:
    """``text``, such as a paragraph or an item of a list, without the marks inside it."""
    return _Marks(text).read() if _MARK.search(text) else text


def _is_word(character: str) -> bool:
    return character.isalnum() and character < _FIRST_UNSPACED


def _opens(before: str, after: str, *, is_italic: bool) -> bool:
    """Whether asterisks between these two characters can begin a mark. "": the text begins or ends there."""
    if not after or after.isspace() or _is_word(before):
        return False
    if before and before in (_ENDS_ITALIC if is_italic else _ENDS):
        return False
    return not is_italic or after not in _IN_A_PATTERN + ",;:)]}|?=<>&%+!^"


def _closes(before: str, after: str, beyond: str, *, is_italic: bool) -> bool:
    """Whether asterisks after ``before`` can end a mark, if no word goes on after them."""
    if not before or before.isspace() or before in "/\\([{":
        return False
    if not is_italic:
        return not (_is_word(after) and before in _ENDS)
    if before in "_-|=<&+" or (after and after in "/\\_([{=+%^&<"):
        return False
    return not (_is_word(after) or (after and after in ".-" and _is_word(beyond)))


def _go_together(one: int, other: int) -> bool:
    """Whether so many asterisks can begin what so many others end."""
    return one == other or _BOLD_ITALIC in (one, other)


class _Marks:
    """Takes the marks out of a text, from its start to its end.

    What it found is in pieces. A mark is one of them, and becomes empty when its partner comes. ``_breaks``
    counts those that are more than a word: a mark can end inside a word only if it holds a part of it, as in
    ``**U**niversal``.
    """

    def __init__(self, text: str) -> None:
        self._text = text
        self._pieces: list[str] = []
        self._breaks = 0
        self._openers: list[_Opener] = []
        self._waiting = [0] * (_BOLD_ITALIC + 1)  # how many openers have so many asterisks
        self._links: dict[int, _Link] = {}  # by the place of the bracket that ends its text
        self._ticks: dict[int, list[int]] = {}  # by their number, where backticks are, the first one last
        for ticks in reversed(list(_TICKS.finditer(text))):
            self._ticks.setdefault(len(ticks[0]), []).append(ticks.start())

    def read(self) -> str:
        """The text without marks."""
        readers: dict[str | None, Callable[[re.Match[str]], int]] = {
            "code": self._read_code,
            "stars": self._read_stars,
            "open": self._read_open,
            "close": self._read_close,
        }
        position = 0
        while mark := _MARK.search(self._text, position):
            self._put(self._text[position : mark.start()])
            reader = readers.get(mark.lastgroup)
            if reader is not None:
                position = reader(mark)
            else:
                self._put(mark[0][1:] if mark.lastgroup == "escape" else mark[0])
                position = mark.end()
        self._put(self._text[position:])
        return "".join(self._pieces)

    def _put(self, piece: str) -> None:
        if piece:
            self._pieces.append(piece)
            self._breaks += not piece.isalnum()

    def _read_code(self, mark: re.Match[str]) -> int:
        """What is between backticks, as it is. They end at the next ones that are as many."""
        places = self._ticks.get(len(mark[0]), [])
        while places and places[-1] < mark.end():
            places.pop()
        code = self._text[mark.end() : places[-1]] if places else ""
        if not code.strip():
            self._put(mark[0])
            return mark.end()
        self._put(code[1:-1] if code[0] == code[-1] == " " else code)  # "`` `a` ``"
        return places[-1] + len(mark[0])

    def _read_open(self, mark: re.Match[str]) -> int:
        link = _LINK.match(self._text, mark.end() - 1)
        if link is not None and not _is_word(self._text[mark.start() - 1 : mark.start()]):
            address = link["address"]
            address = address[1:-1] if address[0] == "<" else address
            self._links[link.end("label")] = _Link(len(self._pieces), address, link.end())
        self._put(mark[0])
        return mark.end()

    def _read_close(self, mark: re.Match[str]) -> int:
        link = self._links.pop(mark.start(), None)
        if link is None:
            self._put(mark[0])
            return mark.end()
        self._pieces[link.index] = ""
        label = "".join(self._pieces[link.index :]).strip()
        if label != link.address:
            self._put(f" ({link.address})" if label else link.address)
        return link.end

    def _read_stars(self, mark: re.Match[str]) -> int:
        start, end, count = mark.start(), mark.end(), len(mark[0])
        index = len(self._pieces)
        self._pieces.append(mark[0])
        if count > _BOLD_ITALIC:
            return end
        before, after = self._text[start - 1 : start] if start else "", self._text[end : end + 1]
        is_italic, left = count == 1, count
        if _closes(before, after, self._text[end + 1 : end + 2], is_italic=is_italic):
            in_a_word = _is_word(before) and _is_word(after)
            if not in_a_word or (after.isalpha() and self._is_part_of_a_word(count)):
                left = self._pair(count)
                self._pieces[index] = "*" * left
        if left == count and _opens(before, after, is_italic=is_italic):
            self._wait(_Opener(index, count, self._breaks))
        elif left == count == 1 and before.strip() and after.strip():
            self._forget_italics()
        return end

    def _forget_italics(self) -> None:
        """This asterisk is inside a pattern, as in ``*Light*.usd``, so one that waits is of a pattern too."""
        if self._waiting[1]:
            self._openers = [opener for opener in self._openers if opener.count != 1]
            self._waiting[1] = 0

    def _is_part_of_a_word(self, count: int) -> bool:
        last = self._openers[-1] if self._openers else None
        return last is not None and last.breaks == self._breaks and last.count == count

    def _wait(self, opener: _Opener) -> None:
        self._openers.append(opener)
        self._waiting[opener.count] += 1

    def _pair(self, count: int) -> int:
        """Take away what goes together with ``count`` asterisks. Returns how many of them have no partner.

        Openers that are nearer and do not go with them have no partner any more, as their mark would end
        inside this one.
        """
        while count and any(n and _go_together(size, count) for size, n in enumerate(self._waiting)):
            opener = self._openers.pop()
            self._waiting[opener.count] -= 1
            if not _go_together(opener.count, count):
                continue
            pairs = min(opener.count, count)
            count -= pairs
            self._pieces[opener.index] = "*" * (opener.count - pairs)
            if opener.count > pairs:
                self._wait(_Opener(opener.index, opener.count - pairs, opener.breaks))
        return count
