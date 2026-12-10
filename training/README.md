# 학습 코드 사용법

시연에는 저장소에 포함된 가중치를 사용합니다. 아래 과정은 AI Hub ‘수어 영상’(103)에 대해 이용 승인을 받은 뒤 개인 PC에서 모델을 다시 학습하거나 시험하려는 경우에 해당합니다. 저장소 루트에서 실행하며, 예시의 `private-data/`와 `runs/`는 Git에서 제외됩니다.

Python 3.12와 NumPy, CPU용 PyTorch를 사용합니다. 영상을 읽는 단계에는 OpenCV와 MediaPipe가 필요합니다. 기록된 추출 환경은 MediaPipe Python 1.2.2, OpenCV 5.0.0입니다. 버전이나 영상 디코더가 달라지면 추출한 관절점과 일부 판정이 달라질 수 있습니다. [AI Hub 수어 영상](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=103)

## 지숫자

아래 구조에 수업에서 사용한 배포 차수의 공식 ZIP을 둡니다. 파일명에 있는 대괄호도 포함합니다.

```text
private-data/
  1.Training/
    [원천]06_crowd_video.zip
    [라벨]01_crowd_morpheme.zip
  2.Validation/
    [원천]01_crowd_video.zip
    [라벨]01_crowd_morpheme.zip
```

```sh
python scripts/prepare_aihub_digit10.py --dataset private-data --model dist/vision/hand_landmarker.task --output runs/digit-coordinates
python scripts/train_aihub_digit10.py --observations runs/digit-coordinates/ai_hub_observations.json --current-model dist/vision/digits-1-10.json --hand-selection right-if-two --output runs/digit-fit
```

첫 명령은 선택된 40개 영상의 라벨 구간에서 10 Hz로 손 좌표를 추출합니다. 두 번째 명령은 Training 좌표로 선형 분류기를 학습하고 Validation 좌표에 현재 표시 규칙을 적용해 세 후보의 결과를 비교합니다. 새 가중치와 평가 요약은 `runs/digit-fit/`에 생성됩니다.

## 두 장소 질문

Training의 관절 좌표 ZIP(키 39583)과 형태소 라벨 ZIP(키 39584)을 이용합니다. 아래 경로는 예시이며 실제 파일이 있는 곳을 지정합니다.

```sh
python training/location/prepare_training.py --keypoints private-data/1.Training/01_real_sen_keypoint.zip --labels private-data/1.Training/01_real_sen_morpheme.zip --output runs/location-training
python training/location/train_locations.py --training runs/location-training --model runs/location-training/location_questions.npz --report runs/location-training/training.json
```

`prepare_training.py`는 평가용 화자가 섞이지 않도록 Training의 REAL01 정면 수행을 선별합니다. `train_locations.py`는 40건으로 신경망을 학습하고 나머지 7건으로 문장 판정의 보류 기준을 설정합니다. Python용 산출물은 NPZ, 웹의 기존 배포 가중치는 `dist/location-weights.json`입니다.

**배포 모델의 다섯 시점 평가.** Validation 실사 영상 ZIP을 이미 보유한 경우 다음처럼 평가할 수 있습니다. 정답 목록은 `evaluation/sentence-clips.csv`의 `expected` 열입니다. 원영상에서 새로 추출한 104차원 좌표만 웹 분류 함수에 전달합니다.

```sh
python training/location/evaluate_five_views.py --archive "private-data/2.Validation/[원천]09_real_sen_video.zip" --output runs/location-replay.csv
```

`predicted`가 `toilet`이면 화장실, `information`이면 안내소, `other`이면 판단 보류입니다. `expected=other`는 여섯 종류의 다른 장소 질문입니다. 이 자료는 이미 개발 중 회귀 비교에 사용했으므로, 새 촬영자에 대한 맹검 시험이 필요한 경우에는 별도의 촬영 세트를 준비해야 합니다.
