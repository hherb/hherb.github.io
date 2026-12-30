# Horst Herb's developer blog

This repository contains a Jekyll site published at https://hherb.github.io.

## Project updates

The **Refresh GitHub activity** workflow checks the repositories listed in
`_data/projects.yml` hourly. It records the newer of GitHub's latest full release
and the latest default-branch commit, using the merged pull request when GitHub
associates one with that commit. The Cairn EHR home card shows the newest of its
projects' updates. Both pages read the same generated `_data/github_activity.json`
file. When an API request fails, the last successful update for that repository
stays in place. The curated update in `projects.yml` is used if there is no snapshot entry.

Run **Refresh GitHub activity** from the Actions tab to refresh immediately.
The workflow commits changed snapshots and requests a build from the existing
GitHub Pages publishing source. To regenerate the snapshot locally, run
`ruby scripts/refresh_github_activity.rb` with Ruby 3.1 or later.
