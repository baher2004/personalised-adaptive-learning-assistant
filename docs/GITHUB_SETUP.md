# GitHub repository: ready, NOT pushed

Nothing has been pushed. Run these only after the team lead approves.

The repo is private. Invite the TA as a collaborator: Settings > Collaborators.
The lecture PDFs (`data/raw/`) are excluded by `.gitignore` for copyright reasons.
No file is over 50 MB, so Git LFS is not needed.

```bash
cd ~/Desktop/NLP_Project6_Main
git init -b main
git add .
git status                                # check: no data/raw/, no __pycache__
git commit -m "NLP Project 6: Personalised Adaptive Learning Assistant (RAG + LLM)"
gh repo create NLP_Project6_Main --private --source . --push
```

After pushing:
- check that `demo/DEMO_VIDEO.mp4` was pushed (21.5 MB, below GitHub's 100 MB limit; team names and the video link are already in `README.md`);
- invite the TA to the repo;
- submit the repository link once per team.
