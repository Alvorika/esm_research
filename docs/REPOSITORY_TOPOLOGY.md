# Repository Topology

Only `${WORKSPACE_ROOT}/.git` was detected during this audit pass; `article`, `baseline`, and `data` are directories inside the parent workspace repository rather than independent nested Git repositories.

| queried_path                                                | repo_root | repo_id | branch | head | remotes | dirty_state    | nested_in_workspace_repo |
| ----------------------------------------------------------- | --------- | ------- | ------ | ---- | ------- | -------------- | ------------------------ |
| ${WORKSPACE_ROOT}                                                  |           |         |        |      |         | not-a-git-repo |                          |
| ${WORKSPACE_ROOT}/article                                          |           |         |        |      |         | not-a-git-repo |                          |
| ${WORKSPACE_ROOT}/baseline                                         |           |         |        |      |         | not-a-git-repo |                          |
| ${WORKSPACE_ROOT}/data                                             |           |         |        |      |         | not-a-git-repo |                          |
| ${WORKSPACE_ROOT}/article/stage1_preprint/final_manuscript_v0      |           |         |        |      |         | not-a-git-repo |                          |
| ${WORKSPACE_ROOT}/article/stage1_preprint/final_manuscript_v0/repo |           |         |        |      |         | not-a-git-repo |                          |

Safety decision: the release package is a standalone publishable tree inside the parent repository. No nested `.git` directory was initialized.
