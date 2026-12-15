# Scrap Broker (free hosting on GitHub)
1. Create a free GitHub account and a new **public** repository.
2. Add file > Upload files: `index.html` and `train.py`.
3. Add file > Create new file, name it `.github/workflows/update.yml`, paste the contents of `update.yml`.
4. Settings > Pages > Source: **GitHub Actions**.
5. Actions > update > Run workflow. The first run downloads history and trains, so it takes a while.

Your site: `https://YOUR-NAME.github.io/REPOSITORY/`

If a run fails, open its log and copy the error. GitHub pauses schedules after 60 days without repository activity.
