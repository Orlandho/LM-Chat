# Últimas comprobaciones de la 2.0.0, 22 de diciembre de 2026

Guía temporal para la máquina con la RTX y Kit 107.3.7. Vive solo en la rama `wip/final-checks-2.0.0`:
no se fusiona, y se borra cuando el trabajo termine. Sustituye a la nota de `wip/handoff-2026-12-22`.

## Estado

- `develop` = `5b080a2`, versión 2.0.0, con los tres jobs del CI en verde. No hay más código pendiente.
- Fusionados desde la nota anterior: #197 y #209 (guardar), #181 (README) y #210 (versión).
- El paso a `main` está abierto como borrador en #211, con la puerta de la release.
- La comparación de `name` a `property` salió de la 2.0.0: LMCHAT-60. Hoy no se toca.

Todo se prueba sobre `5b080a2` exacto, en un worktree nuevo. No se toca el clon principal, que tiene
archivos sin commit del dueño, ni los archivos reales de LM-Chat en la carpeta personal.

```powershell
git fetch origin
git worktree add ..\LM-Chat-worktrees\final -b chore/LMCHAT-35-final-results 5b080a2
cd ..\LM-Chat-worktrees\final
python -m venv .venv   # Python 3.11 a 3.14
.\.venv\Scripts\Activate.ps1
pip install -r requirements-test.txt
```

## Orden

Primero lo que usa la GPU, para dejarla libre antes de las 18:00. Las evaluaciones con Claude y la suite de
Python no la usan y van en paralelo o al final.

### 1. Suite de Kit (LMCHAT-27)

```powershell
./scripts/run_kit_tests.ps1 -KitExe <kit-sdk>\kit.exe
```

Se espera 64 de 64 y salida 0. Guardar el log fuera del repositorio.

### 2. ZIP en un Kit limpio (LMCHAT-27)

Con los mismos pasos que `release.yml`:

```powershell
@'
import shutil, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
top = root / "orlandodorival.lm_chat"
shutil.copytree("exts/orlandodorival.lm_chat", top, ignore=shutil.ignore_patterns("__pycache__"))
for name in ("README.md", "LICENSE"):
    shutil.copy(name, top)
(top / "docs").mkdir(exist_ok=True)
shutil.copy("docs/CHANGELOG.md", top / "docs")
print(shutil.make_archive(f"{root}-v2.0.0", "zip", root, top.name))
'@ | python - "$env:TEMP\lmchat-zip"
```

Se espera una sola carpeta raíz, `orlandodorival.lm_chat/`, y 104 entradas. Después:

1. Extraer el ZIP en una carpeta vacía, fuera del repositorio.
2. Arrancar Kit 107.3.7 con `--portable-root` en otra carpeta vacía, `--ext-folder <carpeta extraída>` y
   `--enable orlandodorival.lm_chat`. No debe haber ninguna otra copia de la extensión en las rutas.
3. Comprobar que la ventana abre, que la versión es la 2.0.0, y desactivar, activar y recargar la extensión sin
   errores en el log.

Anotar el sistema, la versión exacta de Kit, el comando y el SHA-256 del ZIP. El log va a LMCHAT-27, revisado antes:
sin claves, nombres ni rutas personales.

### 3. Evaluaciones con gemma (LMCHAT-41)

LM Studio encendido, gemma-4-12B con contexto de 16384. El id es el que muestre `/v1/models`.

```powershell
python -m evals run --provider lm_studio --model google/gemma-4-12b-qat --repeat 3
```

Son 12 escenarios por 3. Se lanza con el árbol limpio, para que el informe lleve `5b080a2` sin `-dirty`.

### 4. Aceptación en Kit con gemma (LMCHAT-24)

Once escenarios en Kit 107.3.7 con ventana, con un archivo de ajustes y un historial temporales:

1. Carga de la extensión.
2. Chat con streaming.
3. Herramienta de lectura.
4. Herramienta de escritura aprobada, y deshecha con Ctrl+Z.
5. Rechazo de una herramienta.
6. Cancelación a mitad del streaming.
7. `run_python` confirmado.
8. Herramienta de un servidor MCP externo.
9. Error con el servidor apagado.
10. Cambio de proveedor o de modelo.
11. Tiempo por cuadro durante el streaming y durante una edición, con captura del profiler. Objetivo: 16,6 ms.

El registro va en `docs/acceptance/kit-lm-studio.md`, en inglés y con el formato de `cli-lm-studio.md`: fecha, commit,
versión de Kit, modelo, resultado de cada escenario y los fallos también. Los escenarios con Gemini se anotan
como pendientes, porque no hay una clave válida. Si algo no se puede probar, se dice; no se da por hecho.

Un fallo del modelo se anota como resultado. Un fallo de la extensión se corrige con su propio PR a `develop`, y
entonces cambia el commit: se repiten 1, 2 y las evaluaciones.

### 5. Evaluaciones con Claude (LMCHAT-41)

Solo si `LMCHAT_ANTHROPIC_API_KEY` ya está definida en esta máquina. La clave no se lee, no se imprime y no se guarda.
Tope total: 6 USD.

```powershell
$env:ANTHROPIC_API_KEY = [Environment]::GetEnvironmentVariable('LMCHAT_ANTHROPIC_API_KEY', 'User')
python -m evals run --provider anthropic --model claude-haiku-5-5 --repeat 3 --max-output-tokens 16000 --max-cost-usd 1
python -m evals run --provider anthropic --model claude-sonnet-5-6 --repeat 3 --max-output-tokens 16000 --max-cost-usd 2
python -m evals run --provider anthropic --model claude-opus-5-6 --repeat 3 --max-output-tokens 16000 --max-cost-usd 3
Remove-Item Env:ANTHROPIC_API_KEY
```

### 6. Python en Windows

```powershell
python -m pytest
1..50 | ForEach-Object { python -m pytest -q tests/v2/tools/test_mcp.py }
```

En Linux, sobre `5b080a2`: suite completa en verde y 50 de 50.

## Publicar los resultados

1. `python -m evals run --mode replay` y después `python -m evals table --write README.md`.
2. Un informe parcial (`-partial`) no se publica: se repite esa ejecución entera. Un escenario fallido sí se publica.
3. Leer `evals/results`, `evals/cassettes` y el registro de aceptación: sin claves, nombres ni rutas locales.
4. Resolver cada marca: `git grep -n "PENDING("`. Las cifras del CI salen de la ejecución sobre `5b080a2`:
   https://github.com/Orlandho/LM-Chat/actions/runs/51033961744
5. PR de `chore/LMCHAT-35-final-results` a `develop`, revisión independiente, los tres jobs en verde, y fusión con merge
   commit. Solo cambia documentos y resultados, así que las pruebas sobre `5b080a2` siguen valiendo.
6. Anotar la puerta en LMCHAT-35. Con todo cumplido, marcar las casillas de #211 y quitarle el borrador.

No se hace sin el dueño: fusionar a `main`, crear el tag `v2.0.0` y pasar tareas de Jira a Done.
