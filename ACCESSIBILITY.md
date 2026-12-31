# Accessibility

LM Chat has not been tested with a screen reader, with the keyboard only or with high contrast. This page
says what is known today, and how to report a barrier.

## What to expect

- **Command line.** It has the same agent as the window, on a USD file and without Omniverse. Its own output is
  plain text without colors. It asks for approval in words, and takes the answer as a typed letter. With
  `--json`, it prints one JSON object per event, for other tools to read; the approval question is still plain
  text. See [docs/CLI.md](docs/CLI.md).
- **MCP server.** It gives the scene tools to another AI client, so the chat has the accessibility of that
  client. See [docs/MCP_SERVER.md](docs/MCP_SERVER.md).
- **Window in Omniverse.** It is drawn with Omniverse's own toolkit, `omni.ui`. LM Chat sets some of its
  colors and text sizes, with no setting to change them. In the chat window, text has a contrast of at least
  4.5 to 1. What you wrote is in a card at the right, and the answers are at the left, with no words that say who
  speaks. What LM Chat itself says starts with "Note:". One thing is shown by color alone: which saved chat is
  open. Send, Stop, Approve and Deny are buttons without a keyboard shortcut. A question about a change comes
  up as a card at the end of the chat, and the window comes to the front. The header and the line above the prompt say
  in words that it waits. An error is a card at the end of the chat too, and says in words what happened. Approve
  and Deny can be pressed about half a second after the card stands still, with no hurry after that unless you set
  a time limit. The settings are a page of the same window, behind the button with a gear, whose tooltip is
  "Settings". The title of the page names the open tab. A risk or a mistake is written next to its setting, not only
  colored. No button there has a keyboard shortcut. All settings can also be changed in a
  [text file](docs/CONFIGURATION.md#settings-file-and-keys). If the window is a barrier for you, try the command
  line.

## Report a barrier

Open an [issue](https://github.com/Orlandho/LM-Chat/issues/new/choose), with **Blank issue** if the forms do
not fit. Say what you wanted to do, what stopped you, and which system and assistive technology you use, if any. You do not have to explain a
disability, and pictures are optional.

## If you change the window or the command line

- Do not use color alone to say something: write it too.
- Keep the text of the command line readable without colors or cursor movement.
- In the pull request, say what you tried with the keyboard or a screen reader, or that you did not test
  this.
