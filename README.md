# 밀집 블루베리 분할: 백본-헤더 조합 벤치마크

「스마트 농업을 위한 밀집 블루베리 분할 모델의 백본-헤더 조합 벤치마크」(KCC 2026) 연구에서 최인훈(제2저자)이 관리한 학습 코드와 설정입니다.
저자: 윤재훈, 최인훈, 박성문, 안홍렬 (수원대학교)

## 문제

블루베리는 작고 빽빽하게 붙어 자라 가림과 군집 중첩이 심합니다. 일반 데이터셋에서 검증된 분할 모델이 이런 농업 영상에서도 잘 동작하는지 비교했습니다.

## 논문의 실험

- 데이터: AgriVision DB-1 (1,195장)
- 백본 5종: ResNet-50, Swin-Tiny, MiT-B2, PVTv2-B2, UniFormer-Small
- 헤더 5종: FCN, FPN, Mask2Former, LightHam, CCASeg
- 25개 조합을 5회 반복, IoU·Dice·정밀도·재현율과 대응표본 t-검정으로 비교
- 논문의 결론: IoU·Dice·정밀도는 CCASeg + UniFormer-Small, 재현율은 LightHam + MiT-B2가 가장 높음

## 이 저장소에 있는 설정

2026년 5월 20일 커밋 기준이며, 논문의 백본·헤더에 해당하는 것만 골랐습니다.

| 헤더 | ResNet-50 | Swin-T | MiT-B2 | PVTv2-B2 | UniFormer-S |
|---|---|---|---|---|---|
| CCASeg | cv1~3 | cv1~3 | cv1~3 | cv1~3 | cv1~3 |
| Mask2Former | cv1~3 | cv1~3 | cv1~3 | cv1~3 | cv1~3 |
| LightHam | cv1 | - | cv1 | - | - |
| FPN | - | - | cv1 | - | - |
| FCN | - | - | - | - | - |

**논문 결과를 그대로 재현하는 저장소는 아닙니다.** 빠진 조합과 반복이 있고, 아래 조건도 논문 설명과 다릅니다.

| | 논문 | 이 저장소의 설정 |
|---|---|---|
| 분할 | 학습 70 / 검증 10 / 시험 20, 5회 반복 | 영상 단위 6겹 (학습 4 : 검증 1 : 시험 1) |
| 학습률 | 고정 | warmup + poly |

## 사용법

```bash
pip install -e .
# 같은 영상의 프레임이 학습·시험에 나뉘지 않도록 6겹으로 분할
python tools/create_blueberry_6fold_split.py --src <원본 데이터> --out <분할 결과>
# 설정의 DATASET.ROOT, MODEL.PRETRAINED 경로를 환경에 맞게 고친 뒤 실행
python tools/train.py --cfg configs/blueberry_ccaseg_uniformer_s_bcedice_cv1.yaml
python tools/val.py --cfg configs/blueberry_ccaseg_uniformer_s_bcedice_cv1.yaml
```

데이터와 사전학습 가중치는 포함하지 않았습니다.

## 출처

[sithu31296/semantic-segmentation](https://github.com/sithu31296/semantic-segmentation)(MIT, `LICENSE`)과 박성문의 블루베리용 수정본 [seongmoon2/blueberry](https://github.com/seongmoon2/blueberry)를 바탕으로 합니다. 원본 설명은 `docs/UPSTREAM_README.md`에 있습니다.
