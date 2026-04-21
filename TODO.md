# TODO

## Issues to fix
- **Multiple windows handling**: When there are multiple VS Code or Windsurf windows open, the like/dislike (thumbs_up/thumbs_down) actions sometimes don't trigger correctly
  - Need to improve window detection and focus logic in `actions.py`
  - Possibly cache the last active window or improve the priority of which window to target

## Completed
- ✅ IDE-specific keyboard shortcuts (Ctrl+Enter for VS Code approve, Alt+Enter for Windsurf approve, etc.)
