# Live webcam test: observed predictions

Model: `checkpoints/final_model.pth` (S1 augmentation, test acc 0.612), unchanged.
Run with: `python -m app.main --checkpoint checkpoints/final_model.pth` (from macOS Terminal; Terminal needs camera permission)

| Item | Detail |
| --- | --- |
| Date | 29 December 2026 |
| Hardware | Apple MacBook Air 15-inch M3 (2024), CPU only, built-in FaceTime HD camera |
| Software | macOS 27.3.1, Python 3.9.6, PyTorch 2.8.0, OpenCV 4.10.0.84 |
| Participant | 1 person (Udara), consent given |
| Setting | Session 1: dim room light; session 2: lit from the front |
| Typical FPS | 15 (13.8–17.4) |

Predictions are classifications of the visible expression, not of what the person feels.

## 1. The 7 expressions (dim room light, facing camera)

| # | Expression shown | Predicted label | Confidence | Correct? | Notes |
| --- | --- | --- | --- | --- | --- |
| 1 | Happy (closed-mouth smile) | happy | 58% | Yes | Moderate confidence for a small smile |
| 2 | Surprise (eyes wide, mouth open) | surprise | 72% | Yes | Highest confidence among correct predictions |
| 3 | Neutral | neutral | 67% | Yes | Also read neutral 65% with eyes nearly closed |
| 4 | Sad (mouth corners down) | sad | 55% | Yes | |
| 5 | Angry (brows down, lips pressed) | angry | 44% | Yes | Lowest confidence of the correct predictions |
| 6 | Fear (eyes wide, lips stretched, teeth showing) | neutral | 72% | No | Several attempts; fear not predicted with this pose in session 1. Matches fear being the weakest class (test recall 0.30). See failure case 5 |
| 7 | Disgust (nose wrinkled, upper lip raised) | disgust | 63% | Yes | Correct despite disgust being the rarest training class (436 images) |

Correct: 6 / 7

## 2. Failure cases

| # | Condition | Expression shown | Face detected? | Predicted label | Confidence | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Poor lighting (room lights off) | Happy | No | – | – | Haar cascade found no face, so no prediction. FPS rose to 17.4 (no inference) |
| 2 | Glasses | – | – | – | – | Not tested: no glasses available |
| 3 | Side angle (~45°) | Neutral / slight smile | Yes, plus a false second box | sad (face), sad (nose-mouth box) | 63%, 58% | Wrong label, and the detector also boxed part of the face as a second "face" |
| 4 | No face in frame | – | No (correct) | – | – | No box, no false detection on the empty chair |
| 5 | Hand partly covering the mouth (session 2, lit) | Fear (eyes wide, fingers at mouth) | Yes | fear | 51% | Hand did not stop detection or prediction; see section 3, clip B |

## 3. Recorded demo clips (session 2, good lighting)

Two screen recordings, both without audio, merged into `udara_demo_merged.mp4` (18.8 s: clip A then clip B); draft, to be re-recorded. Not committed to GitHub. Lights on in front of the face, plain wall behind. The peak confidence while each expression was held is listed.

### Clip A: six expressions

`Screen Recording 2026-12-29 at 20.56.44.mov` (16.2 s), read once per second.

| Time (s) | Expression shown | Predicted label | Peak confidence | Correct? | Notes |
| --- | --- | --- | --- | --- | --- |
| 0 | Neutral | neutral | 67% | Yes | |
| 1 | Happy (smile) | happy | 98% | Yes | Highest confidence of both sessions; was 58% in dim light |
| 3–4 | Sad | sad | 47% | Yes | Low confidence (38–47%) |
| 5 | Surprise | surprise | 82% | Yes | Was 72% in dim light |
| 6 | Surprise while turning the head | neutral | 34% | No | Label dropped as soon as the face turned |
| 7 | Neutral | neutral | 75% | Yes | |
| 8–10 | Disgust | disgust | 57% | Yes | 34–57% across frames |
| 12–15 | Angry | angry | 40% | Yes | Lowest confidence (31–40%) |

Between expressions the label passed through neutral for about a second (t = 2, 11).

### Clip B: fear

`Screen Recording 2026-12-29 at 22.03.50.mov` (2.6 s), read every 0.5 s.

| Time (s) | Expression shown | Predicted label | Confidence | Correct? | Notes |
| --- | --- | --- | --- | --- | --- |
| 0.0 | Neutral | neutral | 59% | Yes | |
| 0.5–0.8 | Fear (eyes wide, fingers at mouth) | fear | 51% | Yes | 49–51%; only time fear was predicted in either session |
| 1.0 | Fear (same pose) | fear | 39% | Yes | Confidence falling |
| 1.5 | Eyes relaxed, hand still at mouth | sad | 60% | – | Label changed once the eyes relaxed |
| 2.0 | Hand lowered, slight smile | happy | 51% | – | |

7 / 7 expressions recognised while facing the camera across clips A and B; label lost during head turn.

## 4. Observations

- Recognised correctly in both sessions: surprise, neutral, happy, disgust.
- Lighting strongly affects confidence: happy rose from 58% (dim) to 98% (lit) and surprise from 72% to 82%.
- Angry and sad stayed correct but uncertain in both sessions (31–55%).
- Fear: predicted as neutral (72%) with a stretched-mouth pose; recognised only once (up to 51%), with wide eyes and a hand at the mouth, and lost to sad (60%) when the eyes relaxed. Matches the test results, where fear had the lowest recall and was mostly confused with sad and angry.
- Lighting: in a dark room the face detector fails before the CNN is reached, so nothing is predicted.
- Angle: at ~45° the label became sad, and the Haar cascade produced a duplicate box. The frontal-face cascade and the front-facing FER2013 images both limit side views.
- Frame rate: steady at about 15 FPS on CPU; smooth enough for live use.
- Bugs found: none in the code. On macOS the app must run from a terminal that has camera permission; macOS killed the process ("zsh: killed") when permission changed while it was running.
