#!/bin/sh
# Use the repository's own hooks (.githooks): the secret check before every commit and push. Once per clone.
cd "$(git rev-parse --show-toplevel)" && git config core.hooksPath .githooks && chmod +x .githooks/* scripts/check_secrets.py \
  && echo "git hooks installed: .githooks (pre-commit, pre-push)"
