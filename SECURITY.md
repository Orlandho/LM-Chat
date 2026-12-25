# Security policy

## Report a vulnerability

Report it in private, with GitHub's form:
**[Report a vulnerability](https://github.com/Orlandho/LM-Chat/security/advisories/new)**. You need a
GitHub account. Please do not open an issue, a discussion or a pull request about it.

Include:

- the version of LM Chat or the commit, and how you run it: Kit window, command line, MCP server or
  TypeScript agent;
- the steps, with the smallest scene, prompt or server answer that shows the problem;
- what an attacker gains.

Replace real API keys, private scenes and personal paths with made-up ones.

The maintainer answers in that report. LM Chat has one maintainer, so there is no fixed time for an
answer. When a fix is out, the advisory is published, with credit to you if you want it.

## Supported versions

| Version | Gets security fixes |
|---|---|
| The latest 2.x release, and `develop` | Yes |
| 1.x and older | No. Version 2 replaced that code |

## What counts

The [security model](https://github.com/Orlandho/LM-Chat/blob/main/docs/SECURITY_MODEL.md) says what LM Chat protects and what it does not. The
TypeScript agent has [its own rules](https://github.com/Orlandho/LM-Chat/blob/main/ts/agent/README.md#safety). Examples of a
vulnerability:

- a call changes the scene, or acts outside it, without the approval that those pages describe;
- an approval prompt hides or changes part of what will run, in a way that those pages do not mention;
- LM Chat writes the API key of a provider to a log, a saved chat or an error message, or gives it to an MCP
  server that you did not give it to;
- LM Chat's own MCP server for a file changes its input file, changes a file other than the one in `--save-to`, or
  changes the scene when neither `--allow-writes` nor your settings file allows it.

These are known limits, not vulnerabilities:

- code that you approve in `run_python` has all the rights of its process, and it is not a sandbox. It can read
  your API keys, and what it prints goes into the chat;
- text in a scene can steer the model. LM Chat does not ask before it reads the scene. It asks before each
  change, unless you chose to approve changes in advance, and always before it runs Python code;
- when LM Chat is the MCP server, asking you before a call is the job of the MCP client;
- the TypeScript agent runs a tool without asking if its MCP server says that the tool only reads;
- a key in the settings file or in `provider_keys.json` is plain text, which every program of your user can read, and a
  key inside a base URL can show up in an error. Use an environment variable;
- approval prompts show lookalike letters and unusual spaces as they are;
- the rest of [What is not protected](https://github.com/Orlandho/LM-Chat/blob/main/docs/SECURITY_MODEL.md#what-is-not-protected).

Report a problem in Omniverse Kit, OpenUSD, a model server or someone else's MCP server to its own developers.
