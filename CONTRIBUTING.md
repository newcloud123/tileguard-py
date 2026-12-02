# Contributing

Thanks for helping make tiling bugs visible instead of silent.

## Workflow

1. Open an issue with the minimal reproducer: input shape, tile size, overlap, expected output, observed output.
2. Fork and create a branch named `fix/<short-name>` or `feat/<short-name>`.
3. Add a failing test first. A check without a reproducer is not merged.
4. Implement the smallest change that makes the test pass.
5. Run:

   ```bash
   python -m pytest -q
   python -m ruff check tileguard tests
   python -m ruff format --check tileguard tests
   ```

6. Open a PR that states:
   - the failure mode;
   - the root cause;
   - the exact command that fails before and passes after;
   - any upstream issue or PR that motivated the change.

## Review principles

- Prefer explicit tile rectangles over implicit frame-level magic.
- Keep core checks NumPy-only; PyTorch and model adapters stay optional.
- One bug per PR. If you find a second bug, open a second issue.
- Do not rewrite unrelated formatting in legacy files.
- If a behavior is a design choice rather than a bug, document it in `ROADMAP.md` instead of changing defaults.

## Reporting a real upstream bug

If TileGuard finds a bug in another project:

1. Reproduce it with `check_tiling` and save the report.
2. Check the upstream issue tracker for an existing report or competing PR.
3. Respect repository policy: some projects reject unsolicited AI-assisted PRs.
4. Open a focused PR with the reproducer and a regression test.
5. Link the upstream issue/PR in your TileGuard issue so others can follow the outcome.
