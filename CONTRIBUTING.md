# Contributing

Thank you for your interest in contributing!

## Development Workflow

1. Fork the repository and create a topic branch from `main`.
2. Install pure-CPU dev dependencies (`pip install -e ".[dev]"`).
3. Ensure all static and unit test gates pass before opening a Pull Request:
   - Code style check (<=100 chars/line, zero bare `except`, explicit type annotations)
   - Release hygiene check (zero host paths, secrets, or binary weight blobs)
   - Full pure-CPU `pytest` suite
4. Include exact denominators, random seeds, and honest negative results for any benchmark change.

## License

By contributing, you agree that your contributions will be licensed under the Apache-2.0 License.
