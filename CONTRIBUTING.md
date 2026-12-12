# Contributing

Issues and pull requests are welcome.

1. Fork the repository and create a branch from `main`.
2. Set up the environment: `pip install -e ".[dev]" cfn-lint`
3. Make your change and add tests for it.
4. Check that everything passes:

   ```bash
   ruff check src tests && ruff format --check src tests
   cfn-lint template.yaml
   pytest -q
   ```

5. Open a pull request describing what changed and why.

New source files start with the same SPDX header as the existing ones. By contributing, you agree that your work is released under the [MIT License](LICENSE).
