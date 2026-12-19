# 로컬 모델

출처: https://github.com/ultralytics/assets/releases/tag/v8.4.0

Ultralytics 배포 가중치이며 동봉한 라이선스 원문과 upstream 조건을 따릅니다. 기본 모델 두 개는 저장소 최상위에서 `.venv/bin/python -m nova --prepare-models`로 내려받습니다. 실행할 때는 로컬 파일을 읽습니다.

| 파일 | 바이트 | SHA-256 |
|---|---:|---|
| yolo26n-pose.pt | 7878574 | eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9 |
| yolo26n.pt | 5544453 | 9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef |
| yolo26s.pt | 20422725 | 646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b |
| yolo26s-pose.pt | 24151790 | a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646 |
| yolo26m.pt | 44255705 | 401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7 |
| yolo26m-pose.pt | 49036866 | 2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4 |

기본값(2026-12-12부터): 물체·사람 인식 `yolo26m.pt`, 자세(손 들기·흔들기) `yolo26s-pose.pt`, 신뢰도 0.40.
M2 Pro(MPS)에서 로봇 카메라 사진(320x240) 한 장 처리 시간:

| 조합 (탐지 + 자세) | 표현 쇼 (탐지+자세) | 따라가기 (탐지+추적) |
|---|---:|---:|
| n + n (이전 기본) | 16ms | 10ms |
| s + s | 26ms | 14ms |
| **m + s (기본)** | **40ms** | **27ms** |
| m + m | 53ms | 27ms |

같은 사진에서 n은 몸을 숙인 가까운 사람을 확신 없이 둘로 나눠 봤고(0.38, 0.40), s·m은 한 사람으로 0.85·0.87을 줬습니다.
m은 걸어 둔 옷을 0.33~0.39로 사람이라 보기도 해서 기본 신뢰도를 0.40으로 올렸고, 따라가기는 0.50 이상인 사람만 처음 고릅니다.
더 가볍게: `--model models/yolo26s.pt`. 자세도 더 정확하게: `--pose-model models/yolo26m-pose.pt` (표현 쇼에서 한 장 53ms).
