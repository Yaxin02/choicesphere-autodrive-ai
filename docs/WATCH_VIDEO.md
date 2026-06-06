# How to watch the AI demo videos in Cursor

## Option 1 — Built-in video preview (recommended)

1. **Reload Cursor**: `Cmd+Shift+P` → type `Reload Window` → Enter
2. Click the `.mp4` file in the explorer
3. It should open in the **video player** (not as text)

If it still shows as text:
- Right-click the file → **Reopen Editor With...** → **Video Preview**

## Option 2 — Office Viewer extension (installed)

Extension: `cweijan.vscode-office`

- Right-click `autodrive_output.mp4` → **Open With...** → **Office Viewer**

## Option 3 — macOS QuickTime (instant)

Run in terminal:
```bash
open demo/real_driving/output/linkedin_autodrive_ai.mp4
```
or
```bash
open demo/autodrive/output/autodrive_output.mp4
```

## Video files

| File | Description |
|------|-------------|
| `demo/real_driving/output/linkedin_autodrive_ai.mp4` | Real dashcam + AI overlay (LinkedIn) |
| `demo/autodrive/output/autodrive_output.mp4` | Synthetic demo + AI overlay |
