# K-Drive VLM — 한국 도로 규칙을 판단하는 경량 Vision-Language Model

사진을 보고 "지금 좌회전해도 되나요?" 같은 질문에 **한국 도로 규칙으로 판단해 "판정. 근거" 형식으로 답하는** 3B VLM이다.
직접 만든 판단형 VQA 4,461문항으로 Qwen2.5-VL-3B(4bit)를 LoRA 파인튜닝했고, 작은 좌회전 화살표는 신호등 크롭 CNN이 판별하는 하이브리드로 보완했다. 맥북 한 대(Apple Silicon, MLX)에서 학습과 추론을 모두 했다.

- **데이터셋 경로**: [`dataset/`](dataset/) — QA jsonl(train 3,168 / valid 578 / test 715) + Mapillary 사진 264장. AI Hub 원본 사진은 이용약관상 넣지 않았고 파일명만 적었다 → [AI Hub dataSetSn=188](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=188)에서 신청 후 매칭
- **발표**: `docs/presentation/index.html` (5분, 16장), 대본 `docs/SCRIPT_5MIN.md`
- 시각지능 기말 프로젝트 (개인)

## 시스템 카드

| 항목 | 내용 |
|---|---|
| 기반 모델 | Qwen2.5-VL-3B-Instruct (Alibaba), mlx-community 4bit. 비전 인코더 ViT 32블록(패치 14px, 창 어텐션 + 전체 어텐션 4블록) → merger(2×2 → 토큰 1개) → 언어 모델 36층 |
| 학습 방법 | LoRA r16, α32(배율 2), lr 1e-4, batch 1, 답변 토큰에만 loss. v1·v2: 언어 모델 36층 q·k·v·o·gate·up·down (학습 파라미터 2,993만, 0.8%). v3: + 비전 블록 24–31 + merger (3,300만) |
| 입력 / 출력 | 도로 사진 1장 + 한국어 질문 → "판정. 근거" (예: "불가합니다. 적색 신호이고 좌회전 화살표가 없어 좌회전할 수 없습니다.") |
| 하이브리드 | 신호등 위치(라벨 박스 또는 파인튜닝 YOLO11s) → 크롭 32×96 → 작은 CNN으로 좌회전 화살표 판별, 나머지 판단은 VLM |
| 평가 | test 715문항, 답에서 처음 나온 판정 표현만 정답 키와 비교하는 엄격 채점. 같은 주행 블록이 train/test에 섞이지 않게 층화 그룹 분할 |
| 환경 | 맥북(Apple Silicon), MLX. 답 하나 약 2초, 피크 메모리 3.8GB |

### 결과 (test 715문항, 엄격 채점)

| | zero-shot | LoRA v1 | LoRA v2 | LoRA v3 |
|---|---|---|---|---|
| 전체 | 46.4% | 76.2% | 76.9% | 78.2% |
| 깨끗한 부분집합 (565, v1 학습 장면과 안 겹침) | 44.2% | 74.2% | 77.3% | 82.1% |
| 신호등: 좌회전 화살표 (29) | 0% | 0% | 0% | 34% |

| turn_left 69문항 | 정답률 |
|---|---|
| VLM 단독 (v3) | 71% |
| + CNN 화살표 판별 (라벨 박스 위치) | 96% |
| + 파인튜닝 YOLO → CNN (사진만) | 88% |

자세한 표와 오답 분석은 [`docs/RESULTS.md`](docs/RESULTS.md), 문제와 해결 26건은 [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).

### 쓰임과 한계
- 쓰임(제안): 운전 교육 보조(판정과 이유 설명), 블랙박스 사후 설명, 노트북에서 도는 경량 판단 모듈.
- **실제 운전 판단에 쓰면 안 된다.** 연구·교육용 시제품이다.
- 896px 입력에서 멀리 있는 작은 신호등의 색, 표지 숫자 인식이 약하다. 주간 영상만 썼다(야간·우천 없음).
- 체크포인트마다 좌회전 판단 성향이 크게 달라졌다(3,000 vs 3,580 iter). val loss로는 잡히지 않았다.
- 답은 규칙 템플릿 문장이라 표현이 단조롭다.

### 공개 범위
- 공개: 코드(`scripts/`, `demo/`), QA 데이터셋(`dataset/`), 평가 결과(`outputs/*.json`), 문서.
- 비공개: AI Hub 원본·가공 이미지(재배포 불가), LoRA 어댑터·YOLO·CNN 가중치(용량), 발표 영상·사진(AI Hub test 사진 포함). 어댑터는 아래 명령으로 다시 학습할 수 있다.
- 출처: 한국지능정보사회진흥원(NIA) AI Hub 「신호등-도로표지판 인지 영상(수도권)」, Mapillary (CC BY-SA 4.0).

## 사용 모델 / 도구
- Base VLM: [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) (MLX 4bit: [mlx-community/Qwen2.5-VL-3B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-VL-3B-Instruct-4bit))
- 학습/추론: [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) (Apple Silicon, LoRA)
- 영상 추적(데모·데이터 보조): [SAM 2](https://github.com/facebookresearch/sam2)

## 데이터 출처
| 출처 | 용도 | 라이선스 |
|---|---|---|
| Wikimedia Commons (한국 도로표지 카테고리) | zero-shot 탐색 probe | 이미지별 CC (data/raw/commons/meta.json) |
| AI Hub 「신호등/도로표지판 인지 영상(수도권)」 [dataSetSn=188](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=188) 샘플 3,070장 + Validation `c_validation_1280_720_daylight_3` 중 2,981장 | 학습 주 데이터 (신호등 점등상태·제한속도·높이제한 라벨→판단형 QA) | AI Hub 이용약관 |
| Mapillary (서울 bbox) | 학습 보조 데이터 (teacher 초안 + 검수) | CC BY-SA 4.0 |

## 폴더
```
scripts/   수집·라벨·학습·평가 코드
data/raw/  원본 (git 제외)
data/processed/  QA jsonl, probe set
outputs/   평가 결과(json은 공개, 어댑터·데모 이미지는 git 제외)
docs/TROUBLESHOOTING.md  문제/해결 기록
docs/RESULTS.md  실험 결과·오답 분석
dataset/    공개용 데이터셋(QA + Mapillary 이미지) — scripts/export_hf.py 출력
```

## 실행
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install mlx-vlm pillow requests
python scripts/fetch_commons.py data/raw/commons
python scripts/zeroshot_eval.py data/processed/probe_zeroshot.json data/raw/commons outputs/zeroshot_probe.json
python scripts/fetch_mapillary.py data/raw/mapillary --max 1500        # .env에 MAPILLARY_TOKEN
python scripts/build_qa.py --height                                    # 라벨→판단형 QA, 층화 그룹 분할
python scripts/make_train_ds.py data/processed data/train_ds --max-side 896
python scripts/eval_qa.py data/train_ds/test.jsonl outputs/eval_zeroshot.json   # 엄격 채점

# v2: Validation 묶음 추가, (문항유형, 정답)별 상한으로 균형
python scripts/make_train_ds.py data/processed data/train_ds_v2 --max-side 896 --cap-train 200 --cap-test 40
scripts/run_v2_train.sh        # LoRA(language) 학습 → v2 test 평가, 한 번에 하나씩 순차 실행
# v3: 화살표 문항 오버샘플링(data/train_ds_v3) + vision 마지막 8블록·merger LoRA
python scripts/vision_lora_targets.py > outputs/v3_targets.txt    # LoRA 대상 모듈 목록 (last8은 이 중 일부)
scripts/run_v3_train.sh
python scripts/compare_evals.py zero-shot=outputs/eval_v2test_zeroshot.json v2=outputs/eval_v2test_lora_v2.json v3=outputs/eval_v2test_lora_v3.json
python scripts/export_hf.py data/train_ds_v2 dataset   # 공개용(AI Hub 이미지 제외)
python scripts/arrow_rule.py                                 # 색 규칙 화살표 판별(CPU) → outputs/arrow_rule.json
PYTHONPATH=scripts python scripts/hybrid_eval.py outputs/eval_v2test_lora_v3.json   # VLM + 규칙 하이브리드 재채점
# 학습형 화살표 분류기·YOLO (별도 venv: torch, ultralytics, scikit-learn, matplotlib → 아래 CV=~/.cache/kdrive-cv/bin/python)
python scripts/light_crops.py                                # 신호등 크롭 데이터셋 → outputs/light_crops.npz
$CV scripts/arrow_clf.py                                     # 로지스틱 + CNN(시드 3개) → outputs/arrow_clf.json, arrow_cnn.pt
python scripts/make_yolo_ds.py                               # YOLO 데이터셋(심볼릭 링크) → data/yolo_light
scripts/run_yolo_train.sh                                    # yolo11s 파인튜닝(MPS, 메모리 감시) → runs/detect/outputs/yolo_runs/kdrive_light
$CV scripts/arrow_yolo.py coco_s=~/.cache/kdrive-cv/weights/yolo11s.pt ft=runs/detect/outputs/yolo_runs/kdrive_light/weights/best.pt   # 사진→YOLO→CNN
PYTHONPATH=scripts python scripts/hybrid_eval.py --arrow cnn0 outputs/eval_v2test_lora_v3.json   # --arrow rule|logreg|cnn0~2|yolo_coco_s|yolo_ft
python scripts/demo_frames.py outputs/demo_frames "기본 모델=outputs/eval_v2test_zeroshot.json" "LoRA v2=outputs/eval_v2test_lora_v2.json" "LoRA v3=outputs/eval_v2test_lora_v3.json"   # 데모 영상
```

## 발표자료 · 라이브 데모
- 발표자료: `docs/presentation/index.html` 5분 발표용 16장 (브라우저로 열기, ←/→ 이동, f 전체화면, r 현재 장 다시 재생). 이전 33장 다크 버전(부록·LIVE 8편 포함)은 `index_full.html`. 대본은 `docs/SCRIPT_5MIN.md`, 슬라이드별 원고는 `docs/PRESENTATION.md`
  - 영상·사진(`video/`, `film/`, `img/`)은 AI Hub test 사진이 들어 있어 저장소에 넣지 않았다. 제출한 소스코드 압축파일에는 들어 있다.
- 라이브 데모(같은 test 문항을 Base/v1/v2/v3로 실제 생성 + YOLO→CNN→VLM 하이브리드):
```bash
nohup nice .venv/bin/python scripts/mlx_limited.py --mem-gb 8 --cache-gb 1 demo/server.py > logs/demo_server.log 2>&1 &   # :8765 (MLX)
nohup nice ~/.cache/kdrive-cv/bin/python demo/cv_server.py > logs/cv_server.log 2>&1 &                               # :8766 (YOLO·CNN)
open http://127.0.0.1:8765/                      # 장면 칩 클릭, ?s=red_left&auto=1 로 자동 실행
NODE_PATH=~/.cache/pptgen/node_modules node demo/record.js [장면...]   # outputs/demo_live/*.webm 녹화 (playwright)
```

## 다른 앱이 멈추지 않게 (메모리·디스크 안전장치)
- `scripts/mlx_limited.py`: MLX 메모리·캐시 상한을 걸고 학습/평가 실행 (#19)
- `scripts/mem_watchdog.sh`: 시스템 여유 메모리가 20% 미만이면 학습 즉시 종료 (MLX 상한은 soft라서, #23)
- 무거운 작업은 순차 실행, 디스크 여유 5GB 미만이면 중단, `caffeinate -w`로 학습 중에만 잠자기 방지 (#22)

## 데이터셋 구성 (K-Drive QA)
- 판단형 문항: 직진 가능?(신호), 좌회전 가능?(좌회전 화살표·비보호), 적색 우회전(일시정지 후), 제한속도 준수 여부, 높이제한 통과 여부, 금지/지시 표지 의미
- 답 형식: `판정. 근거` (예: "불가합니다. 차량 신호가 적색이므로 정지선 앞에서 정지해야 합니다.") → 판정 키로 엄격 채점
- 품질 관리: 신호등 HSV 색 검증, 가장자리 잘림 제외, Mapillary detections bbox 검증(너비 2% 미만 제외)
- 분할: 주행 블록/시퀀스 단위 층화 그룹 분할(누수 방지)
