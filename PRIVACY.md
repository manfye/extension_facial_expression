# Privacy Policy — Countenance

**Effective date:** 2026-08-09
**Extension:** Countenance (Chrome Extension, v0.1.0+)
**Publisher / Data Controller:** Wistify Sdn Bhd
**Contact:** hello@wistify.app · more info at [wistify.app](https://wistify.app) · or via GitHub issues at this repository

## Summary

Countenance runs **100% on-device**. No video, audio, images, facial data, or inferences ever leave your browser. There is no server, no analytics, no telemetry.

## Data we do NOT collect

- No video frames, screenshots, or tab content are transmitted anywhere.
- No facial measurements, embeddings, landmarks, or expression labels are sent off-device.
- No account, identity, or browsing history is collected.

## Data we DO process — and how

| Data | Where | Why | Retention |
|------|-------|-----|-----------|
| Current tab video frames (during detection) | Offscreen document memory only, never persisted | To detect faces (YuNet) and classify expression (MobileFaceNet) | Frames are discarded immediately after inference |
| Expression change events (label, confidence, speaker id, timestamp) + tab title + start/end time | `chrome.storage.local` on your device only | To show session history (`View session history`) | Until you delete them (per-session Delete or Delete all) or until your retention setting auto-prunes them |
| Settings (overlay style, dev mode, confidence threshold, battery saver, retention days) | `chrome.storage.sync` (synced to your Google account) and `chrome.storage.local` | To remember your preferences | Until you change them |

`speaker id` is a local numeric track id from frame-to-frame face tracking, not a biometric identity. It resets when a face leaves the view or a session ends and has no persistence across browsers.

## Permissions — why each is needed

| Permission | Use |
|------------|-----|
| `tabCapture` | Captures the active browser tab's video when you click **Start detection**. No other tab, no webcam. |
| `desktopCapture` | Fallback only, used automatically if `tabCapture` fails on a given tab (e.g. certain restricted pages). Triggers Chrome's native screen/window picker; capture only starts after you explicitly choose a screen or window. Processed the same as tab video — in-memory, on-device, never recorded or transmitted. |
| `offscreen` + `USER_MEDIA` | Runs on-device ML inference on the captured stream (service workers cannot access DOM/canvas). |
| `storage` | Persists session summaries/events (`chrome.storage.local`) and settings (`chrome.storage.sync`). |
| `scripting` + `activeTab` | Injects the transparent overlay canvas into the captured tab to draw boxes/emoji. |
| `host_permissions` (meet.google.com, *.zoom.us, teams.live.com, teams.microsoft.com, *.whereby.com, *.webex.com) | Auto-enables overlay on common meeting sites without extra prompts. |
| `optional_host_permissions: <all_urls>` | Lets you opt in on any other site where you want the overlay. Chrome shows a grant prompt per origin; if you deny, nothing runs. The overlay only loads on the origin you approve and only after you reload that page. |

`desktopCapture` is requested only as a fallback for `tabCapture` (see permissions table above) and always requires your explicit selection via Chrome's native picker — it is never triggered silently. We do not capture audio (`getUserMedia({audio:false})`) and do not use `host_permissions <all_urls>` at install time.

## Third-party services

None. Models (`face_detection_yunet_2023mar.onnx`, `facial_expression_recognition_mobilefacenet_2022july.onnx`) and WASM runtimes ship inside the package from OpenCV Zoo (Apache-2.0). No external requests are made at runtime.

## User controls

- **Start/Stop detection** controls when any processing happens. No processing when idle.
- **View session history** → expand a session → **Delete** (per-session) or **Delete all** removes summaries and events.
- **Retention days** (popup setting) auto-prunes ended sessions older than the threshold.
- **Revoke site access:** Chrome → Extensions → Countenance → Site access → change or remove an origin you previously granted via optional permissions.

## Chrome Web Store disclosure (Privacy practices tab)

When submitting to the store, declare:

- **Single purpose:** "Overlays live facial-expression cues on your current meeting/interview tab using on-device ML."
- **Data usage:** No data is collected, sold, or transmitted off-device. `chrome.storage.local` holds only expression change events and tab titles locally for history; `chrome.storage.sync` holds only UI settings. No personal data leaves the device.

## Changes

Updates to this policy will be reflected in this file and in store listing notes.

