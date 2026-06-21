# Initializing A Standalone Release Repository

`final_manuscript_v0` is currently inside the parent `/workspace` Git repository. To publish `repo/` as a standalone repository, copy `repo/` outside the parent checkout and then run:

```bash
cd repo
git init
git add .
git commit -m 'stage1 baseline decomposition release package'
```

No nested `.git` directory was created during the audit.
