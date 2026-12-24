<!-- Open this pull request into `develop`, not `main`. CONTRIBUTING.md has the setup and the checks. -->

**Before:** <!-- What happens today, or what is missing. -->

**After:** <!-- What happens with this change. -->

**How**

<!-- What you changed, and why this way. Link the issue if there is one: Fixes #123. -->

**Testing**

<!-- Tick what you ran. Leave the rest empty. -->

- [ ] Python: `ruff check`, `ruff format --check`, `pyright` and `python -m pytest`
- [ ] TypeScript, in `ts/agent`: `npm run check` and `npm run test:e2e`
- [ ] Kit: `scripts/run_kit_tests.ps1` or `scripts/run_kit_tests.sh`
- [ ] New or changed behavior has a test

<!-- Say what you could not test, and whether you used an AI tool. -->
