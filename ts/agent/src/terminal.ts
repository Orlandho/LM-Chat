// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * Text that came from a model, a tool or a server, made safe to print.
 *
 * - {@link safeForTerminal} is for the model's streamed prose: it escapes what can drive
 *   the terminal or reorder the line, and keeps joiners and variation selectors, which
 *   emoji and several scripts need.
 * - {@link revealHidden} is for anything a person decides on (approval questions, tool
 *   names, arguments, server messages): it escapes every character that draws nothing.
 */

/**
 * Inclusive code point ranges that are drawn as nothing or that change how text is
 * drawn. Same table as `HIDDEN_RANGES` in the Python core (`tools/_text.py`), plus the
 * carriage return, which is always escaped here.
 */
const HIDDEN_RANGES: readonly (readonly [number, number])[] = [
  [0x0000, 0x0008], // C0 controls, except tab and line feed
  [0x000b, 0x001f],
  [0x007f, 0x009f], // DEL and C1 controls (0x9b is a one-byte CSI)
  [0x00ad, 0x00ad], // soft hyphen
  [0x034f, 0x034f], // combining grapheme joiner
  [0x0600, 0x0605], // Arabic number signs
  [0x061c, 0x061c], // Arabic letter mark
  [0x06dd, 0x06dd],
  [0x070f, 0x070f],
  [0x0890, 0x0891],
  [0x08e2, 0x08e2],
  [0x115f, 0x1160], // Hangul fillers
  [0x17b4, 0x17b5], // Khmer inherent vowels
  [0x180b, 0x180f], // Mongolian variation selectors
  [0x200b, 0x200f], // zero-width space, joiners, LRM, RLM
  [0x2028, 0x202e], // line and paragraph separators, bidirectional overrides
  [0x2060, 0x206f], // word joiner, invisible operators, isolates
  [0x2800, 0x2800], // braille pattern blank
  [0x3164, 0x3164], // Hangul filler
  [0xd800, 0xdfff], // lone surrogates
  [0xe000, 0xf8ff], // private use
  [0xfe00, 0xfe0f], // variation selectors
  [0xfeff, 0xfeff], // zero-width no-break space (BOM)
  [0xffa0, 0xffa0], // halfwidth Hangul filler
  [0xfff0, 0xfffb], // interlinear annotation
  [0x110bd, 0x110bd],
  [0x110cd, 0x110cd],
  [0x13430, 0x1343f], // Egyptian hieroglyph format controls
  [0x1bca0, 0x1bca3], // shorthand format controls
  [0x1d173, 0x1d17a], // musical symbol format controls
  [0xe0000, 0xe0fff], // tag characters, more variation selectors
  [0xf0000, 0xffffd], // supplementary private use
  [0x100000, 0x10fffd],
];

const codePoint = (code: number): string => `\\u{${code.toString(16)}}`;
const hiddenClass = HIDDEN_RANGES.map(([first, last]) => `${codePoint(first)}-${codePoint(last)}`).join('');

// \p{Cf} also covers format characters added by newer Unicode versions.
const HIDDEN = new RegExp(`[${hiddenClass}\\p{Cf}]`, 'gu');

// Controls, line and paragraph separators, and the bidirectional marks and overrides.
// eslint-disable-next-line no-control-regex -- matching control characters is the point
const TERMINAL_CONTROLS = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]/g;

function escape(char: string): string {
  const code = char.codePointAt(0) ?? 0;
  return code <= 0xffff ? `\\u${code.toString(16).padStart(4, '0')}` : `\\U${code.toString(16).padStart(8, '0')}`;
}

/**
 * Escapes characters that drive the terminal or reorder text. Tabs and newlines are kept,
 * and a Windows line ending becomes a newline.
 */
export function safeForTerminal(text: string): string {
  return text.replaceAll('\r\n', '\n').replace(TERMINAL_CONTROLS, escape);
}

/** Escapes every hidden character. Tabs and newlines are kept. */
export function revealHidden(text: string): string {
  return text.replace(HIDDEN, escape);
}

/** The first `max` UTF-16 units of `text`, without splitting a surrogate pair. */
export function sliceText(text: string, max: number): string {
  if (text.length <= max) return text;
  const last = text.charCodeAt(max - 1);
  return text.slice(0, last >= 0xd800 && last <= 0xdbff ? max - 1 : max);
}
