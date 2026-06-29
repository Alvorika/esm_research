# Standalone Release Repository

This directory is intended to be published as a standalone release repository. If starting from a fresh copied `repo/` tree without Git metadata, initialize it with:

```bash
cd repo
git init
git add .
git commit -m 'stage1 baseline decomposition release package'
```

The public repository should be pushed from the standalone repo root, not from the larger private workspace checkout.
