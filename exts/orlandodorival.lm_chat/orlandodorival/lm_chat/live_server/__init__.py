# SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
# SPDX-License-Identifier: Apache-2.0
"""An MCP server for the stage that is open in Omniverse, for another AI on the same computer.

Claude Code, Codex or any other MCP client connects to ``http://127.0.0.1:PORT/mcp`` with a token and
gets the scene tools. The server runs inside the Omniverse process, on Kit's asyncio loop. Kit has no
MCP SDK, only aiohttp, so the protocol is written here. ``mcp_server/`` is the other server: a process
of its own, over stdio, for a USD file.

Nothing here knows Kit. The server itself knows neither the stage nor how a change is approved: a host
gives a ``LiveStage`` (``port``), which lists the tools and prepares one call, or says why not. That of LM
Chat is ``host.SceneHost``, and ``app.live`` puts both together.

Modules:
    port       the contract with the host: ``LiveStage``, ``LiveCall`` and what a call returns;
    host       LM Chat as the host: the scene tools on the open stage, and what the other AI is told;
    questions  the questions to the user: their line, their timing, and when the user is not asked;
    calls      runs the calls: the time limit, cancellation, and the form of the results;
    messages   reads one JSON-RPC message from bytes, within limits, and writes the answers;
    protocol   MCP: versions, sessions, the methods;
    security   the token, and which requests are refused before their body is read;
    server     HTTP over aiohttp, the connections, start and close.

Protocol (read on 2026-12-24)
    Two forms of MCP are in use, and both are served on the same address, as the specification allows
    (https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning):

    - 2026-07-28, without sessions: every request says its version and its client. Claude Code uses it
      since 2.1.323 (https://code.claude.com/docs/en/mcp).
    - 2025-11-25 and 2025-06-18, with ``initialize`` and a session. Codex sends 2025-06-18, unless the
      user turns on a feature of it (``McpProtocolMode`` in codex-rs/rmcp-client, github.com/openai/codex).

    A client of an older version gets 2025-11-25 as a counter-offer, and anything else an error that
    names the versions. Batches existed only in 2025-03-26, so they are refused.

    Each request gets one ``application/json`` answer, never an event stream. A call waits 50 seconds
    at most, and both clients allow more than that: Claude Code 60 seconds before the first byte, and
    Codex 60 for the whole call (as documented; its source of December 2026 has 300). Progress messages
    would not help: in Claude Code they matter after five minutes, and Codex only logs them. So GET,
    which would open a stream, gets 405.

Calls
    - A call that changes the stage waits for the host, that is, for the user in LM Chat. After
      ``Limits.call_seconds`` the client is told that nobody approved it and that nothing changed.
      That is true whatever happens later: a call has one state, and ``ServedCall.start`` and
      ``ServedCall.end`` exclude each other. The host only prepares a call. The server starts and runs it,
      in one step, so a late approval finds the call ended, whatever the host does.
    - ``notifications/cancelled`` ends a call of the same session. Without sessions, closing the
      connection is the cancellation. The older versions say that a disconnection should not be taken
      for one, because a client could come back for the answer. Here it cannot, so it is one there too:
      a change that nobody hears about must not be made.
    - ``run_python`` and every other EXTERNAL tool are left out of what the host offers, here again.

Security (https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
    The dangers are a web page in the user's browser, which can send requests to this computer, and
    another program or user of the same computer.

    - It listens on 127.0.0.1, and there is no option for another address.
    - A request with an ``Origin`` header comes from a web page: 403, whatever the header says. No answer
      has a CORS header, so a page could not read one either.
    - ``Host`` must be the loopback address and the port. A page that made its own name point to
      127.0.0.1 (DNS rebinding) sends its name there: 421.
    - Every request needs the token in ``Authorization``: 401 before the path, the method or the body
      are looked at. The server keeps only a SHA-256 digest of it, so no log, error or ``repr`` can
      show it, and it compares digests in constant time. A token in the address is not looked at.
    - Size and nesting of a message, connections, calls, sessions and the time to send a request have
      limits (``Limits``). A connection that breaks one is closed. When every connection is taken, the
      oldest one that showed no token makes room.
    - What the user of this computer runs can read the token where the client keeps it. The user's
      approval of each change is what stays then.
"""
