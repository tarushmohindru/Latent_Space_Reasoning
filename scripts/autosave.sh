#!/bin/bash
# Every 30 min: commit changed results/logs under research/ and push to origin/main (safeguard long runs).
cd /root/latent_research
while true; do
  sleep 1800
  git add research/results research/EXPERIMENTS.md research/queue.txt 2>/dev/null
  if ! git diff --cached --quiet; then
    git -c user.name="Claude" -c user.email="noreply@anthropic.com" commit -qm "autosave: results snapshot $(date -u +%FT%TZ)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_019VudLdoudF8iamEokhY1HQ"
  fi
  git push -q origin main 2>&1 | tail -2
done
