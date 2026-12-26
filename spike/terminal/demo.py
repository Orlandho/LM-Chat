"""The session of the prototype: the real agent, the real scene, and a model that follows a script."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sys
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

REPO = Path(os.environ.get("LMCHAT_REPO", Path.home() / "work/LM-Chat"))
sys.path[:0] = [str(REPO / "exts/orlandodorival.lm_chat"), str(REPO)]

from rich.text import Text  # noqa: E402

from orlandodorival.lm_chat.app.settings import AppSettings, ProviderProfile  # noqa: E402
from orlandodorival.lm_chat.cli.session import open_session, open_stage  # noqa: E402
from orlandodorival.lm_chat.domain import Done, FinishReason, Message, ProviderErrorKind, StreamError, TextDelta, ToolCall  # noqa: E402
from orlandodorival.lm_chat.providers import ChatProvider, ModelInfo, ProviderConfig, ProviderKind  # noqa: E402

FAST = float(os.environ.get("LMCHAT_PIECE_S", "0.02"))
ANSWER = """Hay **una celda industrial** con un brazo, una cinta y dos cargas.

## Luces
| Luz | Tipo | Intensidad |
|---|---|---|
| `DomeLight` | cielo | 1000 |
| `WorkstationLight` | panel | 25000 |

## Lo que se puede mover
1. **Brazo**: tres articulaciones, `Joint1_Shoulder`, `Joint2_Elbow` y `Joint3_Gripper`.
2. **Cargas**: la azul y la naranja, esperando fuera de la cinta.

La cinta no tiene animación. Si quieres, hago que las cargas avancen.
"""
MOVE = [
    {"action": "set_transform", "path": "/World/DynamicPayloads/Payload_Blue", "translate": [1, 0, 0.8]},
    {"action": "set_attribute", "path": "/World/Lighting/WorkstationLight", "name": "inputs:intensity", "value": 12000},
    {"action": "create_prim", "path": "/World/ConveyorSystem/Sensor", "prim_type": "Cube"},
]
CODE = '''\
from pxr import UsdGeom

stage.SetTimeCodesPerSecond(24)
stage.SetStartTimeCode(0)
stage.SetEndTimeCode(96)

# La carga azul avanza por la cinta y se detiene en el sensor
carga = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/DynamicPayloads/Payload_Blue"))
carga.SetTranslate((0.2, 0, 0.8), time=0)
carga.SetTranslate((1.0, 0, 0.8), time=72)
print("Animación lista")
'''
LOOP = "import os, time\nos.write(2, b'Warning: noise of USD on stderr\\n')\nwhile True:\n    time.sleep(0.2)\n"


class Script(ChatProvider):
    """Answers by what the message says."""

    def __init__(self) -> None:
        self.calls = 0

    async def list_models(self):
        return (ModelInfo("google/gemma-4-12b"),)

    async def aclose(self) -> None:
        return None

    async def stream(self, request) -> AsyncIterator[object]:
        last = request.messages[-1]
        asked = next(m.content for m in reversed(request.messages) if m.role.value == "user")
        await asyncio.sleep(FAST * 10)
        if last.role.value == "tool":
            result = last.tool_result
            if result.tool_name == "find_prims":
                async for event in self.say(ANSWER): yield event
            elif result.is_error:
                async for event in self.say("No lo hice. La escena sigue como estaba."): yield event
            elif result.tool_name == "run_python":
                async for event in self.say("Listo: la carga azul avanza por la cinta durante **3 segundos** y se detiene en el sensor. Pulsa Play en Omniverse para verla."): yield event
            elif result.tool_name == "apply_scene_ops":
                async for event in self.say("Hecho. La carga azul está sobre la cinta, la luz bajó a `12000` y hay un sensor nuevo en `/World/ConveyorSystem/Sensor`."): yield event
            return
        low = asked.lower()
        if "qué hay" in low:
            async for event in self.call(("scene_snapshot", {}), ("find_prims", {"type_name": "RectLight"})): yield event
        elif "mueve" in low:
            async for event in self.call(("apply_scene_ops", {"ops": MOVE})): yield event
        elif "avance" in low:
            async for event in self.call(("run_python", {"code": CODE})): yield event
        elif "bucle" in low:
            async for event in self.call(("run_python", {"code": LOOP})): yield event
        elif "apagado" in low:
            yield StreamError(ProviderErrorKind.NETWORK, "Cannot connect to host 127.0.0.1:1234", retryable=False)
        elif "largo" in low:
            async for event in self.say(ANSWER * 40): yield event
        else:
            async for event in self.say(f"Recibí {len(asked)} caracteres en {asked.count(chr(10)) + 1} líneas."): yield event

    async def say(self, text: str):
        step = 4
        for at in range(0, len(text), step):
            yield TextDelta(text[at:at + step])
            await asyncio.sleep(FAST)
        yield Done(Message.assistant(text), FinishReason.STOP)

    async def call(self, *calls):
        made = []
        for name, arguments in calls:
            self.calls += 1
            made.append(ToolCall(f"c{self.calls}", name, json.dumps(arguments, ensure_ascii=False)))
        yield Done(Message.assistant("", tool_calls=tuple(made)), FinishReason.TOOL_CALLS)


async def make(driver=None):
    from ui import Gate, Terminal

    folder = Path(tempfile.mkdtemp())
    file = folder / "celda_industrial.usda"
    shutil.copyfile(REPO / "examples/stages/gemini_industrial_cell.usda", file)
    stage = open_stage(file)
    config = ProviderConfig(ProviderKind.OPENAI_COMPAT, "http://127.0.0.1:1234/v1")
    settings = AppSettings((ProviderProfile("LM Studio", config, default_model="google/gemma-4-12b"),), "LM Studio")
    gate = Gate()
    session = await open_session(stage, settings, approval=gate, enable_python=True, provider_factory=lambda _c: Script())
    banner = Text.assemble(
        ("LM Chat", "bold #58b3c0"), ("  in the terminal\n", "#b4b8c0"),
        ("model    ", "#8d929b"), "google/gemma-4-12b", (" · LM Studio, on this computer\n", "#b4b8c0"),
        ("stage    ", "#8d929b"), "celda_industrial.usda", (" · written only when you save\n", "#b4b8c0"),
        ("asks     ", "#8d929b"), ("before each change, and always before Python code", "#b4b8c0"),
    )
    return Terminal(session, gate, banner, file.name, driver), session


async def main() -> int:
    from own_screen import OwnDriver, own_screen

    noise: list[str] = []
    with own_screen(noise.append):
        app, session = await make(OwnDriver)
        OwnDriver.code_runs = staticmethod(lambda: app.code_runs)
        loop = asyncio.get_running_loop()
        signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(app.stop_turn))  # as cli.main does
        code = await app.run_async()
        await session.aclose()
    print("\n\n".join(app.transcript))
    print(f"[left with {code}; {len(noise)} lines kept away from the screen: {noise[:2]}]")
    return code or 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
