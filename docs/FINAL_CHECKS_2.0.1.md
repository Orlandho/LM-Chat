# Comprobaciones de la 2.0.1 en Omniverse, 23 de diciembre de 2026

Guía temporal para la PC con la RTX y Kit 107.3.7. Vive solo en la rama `wip/checks-2.0.1`: no se fusiona, y se
borra cuando el trabajo termine.

## Estado

- La rama junta los seis arreglos sobre `develop` `5226d9a`, en el commit `6f81e24`, sin contar esta guía.
- Fuera de Omniverse ya pasó todo: 3131 pruebas de Python, 0 grabaciones caducadas, y cada PR en el CI.
- El código de `kit/` solo se ha ejecutado con sustitutos de `omni`. Falta esta prueba real.

| Tarea | PR | Rama |
|---|---|---|
| LMCHAT-87 | #223 | `test/LMCHAT-87-safety-net` |
| LMCHAT-86 | #224 | `fix/LMCHAT-86-fast-move` |
| LMCHAT-77 | #225 | `fix/LMCHAT-77-group-keeps-content` |
| LMCHAT-85 | #226 | `fix/LMCHAT-85-python-off` |
| LMCHAT-83 | #227 | `fix/LMCHAT-83-approval-stage` |
| LMCHAT-84 | #228 | `fix/LMCHAT-84-conversation-safety` |

## Reglas

- Todo en un worktree nuevo. No se toca el clon principal ni los archivos reales de LM-Chat en la carpeta personal:
  se usa una carpeta personal temporal, como en la aceptación de la 2.0.0.
- El modelo es el local de LM Studio. No hace falta ninguna clave ni gastar dinero.
- Las cifras de rendimiento de Omniverse no van al repositorio ni a un PR: van a un comentario privado de Jira.
- Si algo falla, se arregla en la rama de su tarea y se vuelve a juntar aquí. No se fusiona nada en `develop` sin el
  sí del dueño.

```powershell
git fetch origin
git worktree add ..\LM-Chat-worktrees\checks-2.0.1 origin/wip/checks-2.0.1
cd ..\LM-Chat-worktrees\checks-2.0.1
```

## 1. Suite de Kit

```powershell
./scripts/run_kit_tests.ps1 -KitExe <kit-sdk>\kit.exe
```

Se esperan 88 pruebas y salida 0: smoke 20, acceptance 9, history 31, scene gateway 18, editing 5 y Python executor 5.
Las 22 nuevas no se han ejecutado nunca en Kit. Mirar primero estas, que dependen de cómo se porte Kit:

- `test_a_turn_goes_on_in_the_stage_that_its_python_opened`: `new_stage()` tiene que haber cambiado de escena cuando
  termina el código. Si Kit lo deja para después, la edición siguiente se rechaza: es seguro, pero hay que decirlo.
- `test_a_stage_event_ends_the_session_approval`: usa los eventos de escena abierta y cerrada.
- `test_closing_during_a_turn_keeps_the_turns_another_app_saved`: el guardado al cerrar.

## 2. Permisos y escena, LMCHAT-83

Con una escena guardada, no con la vacía del inicio.

1. Pedir "crea un cubo". Con el aviso abierto, **File > New** y después **Approve**. Ninguna de las dos escenas cambia, y
   la ventana dice "Not run: another stage was opened...".
2. Repetirlo con `run_python`, con el ajuste del punto 4 encendido.
3. Pedir otro cubo, marcar la casilla de la sesión y aprobar. Sale la fila "Stage changes are approved for this session." y
   la edición siguiente no pregunta.
4. Volver a activarla y probar cada salida por separado: el botón **Ask again**, un chat nuevo, abrir un chat guardado y
   abrir otra escena. Cada vez la fila desaparece y la edición siguiente pregunta.
5. Con la fila visible, pedir una textura con una dirección `https://`. Pregunta y dice por qué.
6. Con un aviso abierto en una escena sin título, **Save As**. Anotar si Kit la trata como otra escena.
7. Mirar que la fila, la casilla y el motivo se lean enteros, sin cortes.

## 3. Turnos que salen mal, LMCHAT-84

1. Aprobar una edición, pulsar **Stop** mientras el modelo contesta y preguntar "¿qué cambiaste?". Nombra la edición.
2. Lo mismo, pero cerrando Kit en lugar de pulsar Stop. Al abrirlo otra vez, el turno sigue en el chat.
3. En LM Studio, cargar el modelo con un contexto pequeño, por ejemplo 4096, y pegar un texto más largo. Después escribir
   "hola". Sale el aviso de que la conversación no cabe y el modelo contesta. Copiar el texto exacto del error de LM
   Studio: en el código, uno de los textos está puesto de memoria.
4. Con un límite de salida bajo, una respuesta cortada dice que está incompleta y por qué.

## 4. Python apagado, LMCHAT-85

1. Sin el ajuste, pedir "exporta esta escena a glTF". El modelo dice que Python está apagado y cómo encenderlo.
2. Hacer lo que dice, copiando su texto tal cual, con el archivo de ajustes ausente y con uno de la 2.0.0. Apagar y encender la
   extensión. Queda en "Ready".
3. Pedir algo que necesite Python. El aviso muestra, encima del código y sin bajar, que Ctrl+Z no lo deshace todo.
4. Apagarlo y abrir un chat que ya usó Python. La conversación sigue.

## 5. El comando de agrupar de Kit, LMCHAT-77

El arreglo es para la CLI y el servidor MCP. Falta saber si el comando de Kit pierde lo mismo. En una escena vacía, en
**Window > Script Editor**:

```python
import omni.usd, omni.kit.commands
stage = omni.usd.get_context().get_stage()
stage.GetRootLayer().ImportFromString('''#usda 1.0
def Xform "Chair"
{
    def Cube "Leg"
    {
        double size = 3
    }
}
def Xform "Copy" (
    prepend references = </Chair>
)
{
    over "Leg"
    {
    }
}
''')
omni.kit.commands.execute("GroupPrims", prim_paths=["/Chair/Leg", "/Copy"])
for p in stage.TraverseAll(): print(p.GetPath(), p.IsDefined(), repr(p.GetTypeName()))
```

Si `/Group/Copy/Leg` sale con `False ''`, Kit pierde el contenido. Repetir con las dos rutas al revés. No se arregla aquí:
se anota en LMCHAT-77.

## 6. Mediciones que pide el plan

1. Límite de deshacer: abrir Kit con `--/exts/omni.kit.commands/maxUndoStackSize=6`, hacer más de seis ediciones y ver qué
   deshace Ctrl+Z.
2. Una edición con la capa activa en una subcapa: comprobar en qué capa queda escrita.
3. FPS, LMCHAT-75: 30 ediciones alternando con LM-Chat y con Kit solo, con la PC sin otra carga. Las cifras van a un
   comentario privado de LMCHAT-75.

## Al terminar

1. En `docs/QA_MATRIX.md`, quitar "The tests added for 2.0.1 have not run in Kit yet" y, en `README.md`, cambiar "66 Kit tests".
2. Anotar en cada tarea de Jira el resultado, con el commit probado y la versión de Kit.
3. Avisar al dueño con el resultado y pedirle el sí para fusionar.
