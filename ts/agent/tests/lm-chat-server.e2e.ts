// SPDX-FileCopyrightText: Copyright (c) 2026 Orlando Dorival
// SPDX-License-Identifier: Apache-2.0
/**
 * The built command (`dist/bin.js`) against LM-Chat's own MCP server, both as real
 * processes. Only the model is scripted, by a local server that speaks each provider's
 * streaming format. The results are checked in the USD files, reopened with usd-core.
 *
 * Needs a Python with the packages of requirements-test.txt: LMCHAT_PYTHON, else the
 * repository's .venv, else `python`. Without one, the tests are skipped with a message on
 * a developer's machine and fail in CI.
 */
import { execFileSync, spawn } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync, writeSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { AgentEvent } from '../src/loop.ts';
import type { ProviderName } from '../src/types.ts';
import { DEMO_STEPS, fakeProviderEnv, startFakeProvider, type FakeProvider, type Step } from './helpers/fake-provider.ts';

const local = (path: string): string => fileURLToPath(new URL(path, import.meta.url));
const REPO = local('../../../');
const EXTENSION = join(REPO, 'exts', 'orlandodorival.lm_chat');
const EXAMPLE = join(REPO, 'examples', 'stages', 'gemini_industrial_cell.usda');
const BIN = local('../dist/bin.js');

const FIND = 'mcp__lm-chat__find_prims';
const APPLY = 'mcp__lm-chat__apply_scene_ops';
const UNDO = 'mcp__lm-chat__undo_last';
const SAVE = 'mcp__lm-chat__save_stage';
const READ_TOOLS = [
  'mcp__lm-chat__scene_snapshot',
  'mcp__lm-chat__describe_prim',
  FIND,
  'mcp__lm-chat__audit_missing_assets',
  'mcp__lm-chat__get_layer_stack',
];

const CRATE = '/World/Crate';
const EDIT = DEMO_STEPS.find((step) => 'tool' in step && step.tool === APPLY) as Step;
const DONE: Step = { text: 'Done.' };

function findPython(): string | undefined {
  const chosen = process.env['LMCHAT_PYTHON'];
  const candidates =
    chosen !== undefined && chosen !== ''
      ? [chosen]
      : [join(REPO, '.venv', 'Scripts', 'python.exe'), join(REPO, '.venv', 'bin', 'python'), 'python'];
  const python = candidates.find((command) => {
    try {
      execFileSync(command, ['-c', 'import mcp, pxr'], { stdio: 'ignore', timeout: 60_000 });
      return true;
    } catch {
      return false;
    }
  });
  if (python === undefined) {
    const message =
      `no Python with the packages mcp and usd-core (tried: ${candidates.join(', ')}). ` +
      'Install requirements-test.txt, or set LMCHAT_PYTHON to the interpreter.';
    if (process.env['CI'] !== undefined || chosen !== undefined) throw new Error(message);
    // Not console.warn: Vitest does not print the console of a file whose tests are all skipped.
    writeSync(2, `SKIPPED the tests against LM-Chat's MCP server: ${message}\n`);
  }
  return python;
}

const python = findPython();

/** Everything authored in a USD file, as `read_stage.py` prints it. */
interface Stage {
  stage: Record<string, unknown>;
  prims: Record<string, { type: string; properties: Record<string, { value?: string; targets?: string[] }> }>;
}

function readStage(file: string): Stage {
  return JSON.parse(execFileSync(python ?? '', [local('./fixtures/read_stage.py'), file], { encoding: 'utf8' })) as Stage;
}

/** The new crate apart from the rest, which must equal the original. */
function splitCrate(file: string): { crate: Stage['prims'][string] | undefined; rest: Stage } {
  const { stage, prims } = readStage(file);
  const { [CRATE]: crate, ...others } = prims;
  return { crate, rest: { stage, prims: others } };
}

/** What the example holds. Every scenario starts from a copy of it. */
const original: Stage = python === undefined ? { stage: {}, prims: {} } : readStage(EXAMPLE);

type ToolResult =Extract<AgentEvent, { type: 'tool_result' }>;

interface Run {
  readonly code: number | null;
  readonly results: readonly ToolResult[];
  readonly end: Record<string, unknown>;
  readonly stderr: string;
  readonly questions: number;
}

describe.skipIf(python === undefined).each(['openai', 'anthropic', 'gemini'] as const)(
  "lmchat-agent (%s format) with LM-Chat's MCP server",
  (provider: ProviderName) => {
    let folder = '';
    let stage = '';
    let output = '';
    let fake: FakeProvider;

    beforeEach(() => {
      // A space in the path: the command line has to quote it on every system.
      folder = mkdtempSync(join(tmpdir(), 'lmchat e2e-'));
      mkdirSync(join(folder, 'home'));
      stage = join(folder, 'cell.usda');
      output = join(folder, 'out.usda');
      copyFileSync(EXAMPLE, stage);
    });

    afterEach(async () => {
      await fake.close();
      // No scenario may touch the input file or leave anything else behind.
      const same = readFileSync(stage).equals(readFileSync(EXAMPLE));
      const files = readdirSync(folder).filter((name) => name !== 'out.usda');
      const home = readdirSync(join(folder, 'home'));
      rmSync(folder, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
      expect(same, 'the input stage is unchanged').toBe(true);
      expect(files.sort()).toEqual(['cell.usda', 'home']);
      expect(home).toEqual([]);
    });

    /** Runs one turn. `answers` are typed at the approval questions, in order. */
    async function runAgent(steps: readonly Step[], serverFlags: string[], answers?: readonly string[]): Promise<Run> {
      fake = await startFakeProvider(steps);
      const server = [python ?? '', '-m', 'orlandodorival.lm_chat.mcp_server', '--stage', stage, ...serverFlags];
      const home = join(folder, 'home');
      const child = spawn(
        process.execPath,
        [
          ...(answers === undefined ? [] : ['--import', new URL('./fixtures/force-tty.ts', import.meta.url).href]),
          BIN,
          ...['--provider', provider, '--json', '--max-retries', '0'],
          ...['--mcp', server.map((word) => `"${word}"`).join(' ')],
          ...['--mcp-env', `PYTHONPATH=${EXTENSION}`],
          'Put a crate in the cell',
        ],
        {
          // Not the caller's environment: it may hold real keys, and the real home folder.
          env: {
            PATH: process.env['PATH'],
            SystemRoot: process.env['SystemRoot'],
            TEMP: folder,
            HOME: home,
            USERPROFILE: home,
            APPDATA: home,
            LOCALAPPDATA: home,
            ...fakeProviderEnv(provider, fake.url),
          },
        },
      );
      let stdout = '';
      let stderr = '';
      let questions = 0;
      child.stdout.setEncoding('utf8').on('data', (chunk: string) => (stdout += chunk));
      child.stderr.setEncoding('utf8').on('data', (chunk: string) => {
        stderr += chunk;
        const asked = stderr.split('with arguments:\n').length - 1;
        for (; questions < asked; questions += 1) child.stdin.write(`${answers?.[questions] ?? 'n'}\n`);
      });
      if (answers === undefined) child.stdin.end();
      const code = await new Promise<number | null>((resolve, reject) => {
        child.once('error', reject);
        child.once('close', resolve);
      });
      child.stdin.destroy();
      const events = stdout
        .split('\n')
        .filter((line) => line !== '')
        .map((line) => JSON.parse(line) as AgentEvent);
      const end = events.at(-1);
      if (end?.type !== 'turn_end') throw new Error(`the turn did not end (exit ${String(code)}):\n${stderr}`);
      return {
        code,
        results: events.filter((event) => event.type === 'tool_result'),
        end: { ...end },
        stderr,
        questions,
      };
    }

    const outcomes = (run: Run): string[] => run.results.map((result) => `${result.name} ${result.outcome}`);

    it('answers a question about the stage without asking for approval', async () => {
      const run = await runAgent([{ tool: FIND, args: { type_name: 'Cube' } }, DONE], [], []);
      expect(run.code).toBe(0);
      expect(run.end).toMatchObject({ reason: 'completed', rounds: 2, text: 'Done.' });
      expect(run.questions).toBe(0);
      expect(outcomes(run)).toEqual([`${FIND} ok`]);
      // The paths the model gets are the cubes that usd-core finds in the file.
      const found = run.results[0]?.content.match(/^\/World\S*$/gm);
      const cubes = Object.entries(original.prims).filter(([, prim]) => prim.type === 'Cube');
      expect(cubes.length).toBeGreaterThan(0);
      expect(found).toEqual(cubes.map(([path]) => path));
      // The second request carries that result back to the provider.
      expect(fake.requests).toHaveLength(2);
      expect(JSON.stringify(fake.requests[1]?.body)).toContain(cubes[0]?.[0]);
    });

    it('applies and saves an approved edit', async () => {
      const run = await runAgent([EDIT, { tool: SAVE, args: {} }, DONE], ['--allow-writes', '--save-to', output], ['y', 'y']);
      expect(run.stderr).toContain(`Tool ${APPLY} (may change or delete data)`);
      expect(run.stderr).toContain('"material_path":"/World/Materials/AlertOrange"');
      expect(run.questions).toBe(2);
      expect(outcomes(run)).toEqual([`${APPLY} ok`, `${SAVE} ok`]);
      const { crate, rest } = splitCrate(output);
      expect(crate?.type).toBe('Cube');
      expect(crate?.properties['xformOp:translate']?.value).toBe('Gf.Vec3d(2.0, 1.0, 0.5)');
      expect(crate?.properties['material:binding']?.targets).toEqual(['/World/Materials/AlertOrange']);
      expect(rest).toEqual(original);
    });

    it('leaves no file when the edit and the save are denied',async () => {
      const run = await runAgent([EDIT, { tool: SAVE, args: {} }, DONE], ['--allow-writes', '--save-to', output], ['n', 'n']);
      expect(run.code).toBe(0);
      expect(run.questions).toBe(2);
      expect(outcomes(run)).toEqual([`${APPLY} denied`, `${SAVE} denied`]);
      expect(existsSync(output)).toBe(false);
    });

    it('saves the stage without an edit that was denied', async () => {
      const run = await runAgent([EDIT, { tool: SAVE, args: {} }, DONE], ['--allow-writes', '--save-to', output], ['n', 'y']);
      expect(outcomes(run)).toEqual([`${APPLY} denied`, `${SAVE} ok`]);
      expect(readStage(output)).toEqual(original);
    });

    it('denies the edit when there is no terminal to ask on', async () => {
      const run = await runAgent([EDIT, { tool: SAVE, args: {} }, DONE], ['--allow-writes', '--save-to', output]);
      expect(run.questions).toBe(0);
      expect(outcomes(run)).toEqual([`${APPLY} denied`, `${SAVE} denied`]);
      expect(existsSync(output)).toBe(false);
    });

    it('offers no way to write without --allow-writes', async () => {
      const run = await runAgent([EDIT, DONE], [], ['y']);
      expect(fake.requests[0]?.tools).toEqual(READ_TOOLS);
      // The model asks for the tool anyway: the agent rejects it before the server.
      expect(run.questions).toBe(0);
      expect(outcomes(run)).toEqual([`${APPLY} invalid`]);
      expect(existsSync(output)).toBe(false);
    });

    it('reverts an edit with undo_last', async () => {
      const second: Step = { tool: APPLY, args: { ops: [{ action: 'delete_prims', paths: ['/World/ConveyorSystem'] }] } };
      const steps = [EDIT, second, { tool: UNDO, args: {} }, { tool: SAVE, args: {} }, DONE];
      const run = await runAgent(steps, ['--allow-writes', '--save-to', output], ['y', 'y', 'y', 'y']);
      expect(outcomes(run)).toEqual([`${APPLY} ok`, `${APPLY} ok`, `${UNDO} ok`, `${SAVE} ok`]);
      // Only the last change is gone: the conveyor is back and the crate is still there.
      const { crate, rest } = splitCrate(output);
      expect(crate?.type).toBe('Cube');
      expect(rest).toEqual(original);
    });
  },
);

describe.skipIf(python === undefined)('read_stage.py', () => {
  it.each([
    ['a size', 'double size = 0.12', 'double size = 0.13'],
    ['the units', 'metersPerUnit = 1', 'metersPerUnit = 0.01'],
    ['the up axis', 'upAxis = "Z"', 'upAxis = "Y"'],
    ['the default prim', 'defaultPrim = "World"', 'defaultPrim = "Other"'],
    ['an API schema', '"PhysicsMaterialAPI"', '"PhysicsMassAPI"'],
  ])('notices a change of %s', (_name, before, after) => {
    const text = readFileSync(EXAMPLE, 'utf8');
    expect(text).toContain(before);
    const folder = mkdtempSync(join(tmpdir(), 'lmchat-e2e-'));
    try {
      const file = join(folder, 'changed.usda');
      writeFileSync(file, text.replace(before, after));
      expect(readStage(file)).not.toEqual(original);
    } finally {
      rmSync(folder, { recursive: true, force: true });
    }
  });
});
