# 후점핑 (WHO jumping) — mmWave 낙상 및 호흡 이상 감지 통합 시스템

TI IWR6843ISK 60GHz mmWave 레이더 기반 비접촉 호흡·낙상 감지 및 3D 통합 돌봄 모니터링 시스템입니다.

## 빠른 실행 (원클릭 통합 구동)

가상환경(`.venv`)이 이미 구성되어 있습니다. 아래 명령 한 줄로 **백엔드 API + DB + 3D 관제 웹 대시보드 + 실제 TI IWR6843ISK 레이더 파이프라인**을 동시에 실행할 수 있습니다.

### 1) 실제 TI IWR6843ISK 레이더(1대 단일) 연결 구동
장치 관리자에서 COM 포트를 확인한 뒤 실행합니다(기본 CLI=`COM4`, DATA=`COM3`).
```powershell
cd C:\capstone\radar_toolbox_4_20_00_07\capstone
.\.venv\Scripts\python.exe run_system.py --cli-port COM4 --data-port COM3 --open-browser
```
실행 후 브라우저에서 **`http://127.0.0.1:8000/`** 접속 (Swagger API 문서: `http://127.0.0.1:8000/docs`).

### 1-B) 듀얼 TI IWR6843ISK 레이더(2대 교차 배치 · 3D 공간 정합 융합) 구동
2번째 레이더의 COM 포트(`--radar2-cli-port`, `--radar2-data-port`)와 설치 위치/각도를 지정하면 **공통 3D 월드 좌표 정합 · 사각지대 보완 점군 융합 · SNR/방향각 가중 호흡 융합**이 즉시 활성화됩니다.
```powershell
.\.venv\Scripts\python.exe run_system.py `
  --cli-port COM4 --data-port COM3 --sensor-height 2.0 --sensor-tilt 15 `
  --radar2-cli-port COM8 --radar2-data-port COM7 --radar2-height 2.0 --radar2-tilt 15 --radar2-yaw 90 --radar2-offset-x 2.2 --radar2-offset-y 2.0 `
  --open-browser
```
(`radar_calibration.json` 자동 정합 파일이 있을 경우 `--calibration-file radar_calibration.json`으로 간편하게 불러올 수 있습니다.)

### 2) 백엔드 API + 3D 웹 대시보드만 단독 구동
```powershell
.\.venv\Scripts\python.exe run_system.py --server-only --open-browser
```

### 3) DB 백엔드 전환 (`auto` / `sqlite` / `postgres`)
- 기본값(`--db auto`): PostgreSQL이 연결 가능하면 PostgreSQL을 사용하고, 미연결 시 로컬 SQLite(`data/capstone_local.db`)로 자동 전환해 별도 설정 없이 즉시 동작합니다.
- PostgreSQL 17/18 강제 사용:
  ```powershell
  $env:PGPASSWORD="your_password"
  .\.venv\Scripts\python.exe run_system.py --db postgres --cli-port COM4 --data-port COM3
  ```

## 프로젝트 구조
- `run_system.py`: FastAPI + 3D 웹 + 단일(1대)/듀얼(2대) 실제 레이더 원클릭 통합 런처
- `my_radar_extractor.py`: TI IWR6843ISK 이중 UART 수집(15샘플 순환 파형 중첩 정합 포함), 1대/2대 실시간 전송, 맞춤형 공간 `rest_zones` 실시간 핫리로드, CSV 로거, `--replay` 오프라인 재분석
- `multi_radar_fusion.py`: 2대 레이더 6자유도 3D 월드 좌표 정합(Kabsch 자동 외부 캘리브레이션 포함), 점군 병합 클러스터링, 가려짐 보완 낙상 판별 및 방향각/SNR 가중 호흡 융합 엔진
- `room_layout_manager.py` & `room_layout_studio.html`: 방문요양보호사용 가구별 맞춤형 2D/3D 공간 배치 스튜디오 (원룸·ㄱ자·ㄴ자 등 자유 다각형 편집, 레이더 FOV/사각지대 실시간 계산, 침대·소파 `FallConfig.rest_zones` 및 `radar_calibration.json` 자동 연동, `http://127.0.0.1:8000/studio`)
- `breath_signal_pipeline.py`: 5단계 PC 신호 처리 (Static Clutter Removal → 3D DBSCAN → 3D Kalman → Phase Unwrap → 0.1~0.5Hz BPF → FFT/Peak Hybrid)
- `fall_detector.py`: 바닥 기준 3D 좌표 보정 및 다중 조건 낙상 판별기 (실측 착석 오탐 방지 + 바닥 무동작 점군 소실 시 낙상 상태 래칭 유지 + 기립 실측 복귀 판별)
- `care_dashboard.html`: 3D 통합 관제 웹 대시보드 (가구별 다각형 맞춤 평면·1대/2대 센서 점군 시각화 + DB 주간 건강 리포트 실시간 연동·아카이브 생성, `GET /`에서 직접 제공)
- `db/`: FastAPI 백엔드(`vital_api.py`, 다중 프로세스 센서 자동 융합·공간 레이아웃 API(`/studio`, `/api/v1/room-layouts`)·`POST /api/v1/weekly-reports/generate` 포함), PostgreSQL 17/18 연동(`postgres_db.py`), SQLite 로컬 폴백(`sqlite_store.py`), 14일 가중 리포트(`summary_report.py`), 보관 배치(`retention_batch.py`), SQL 마이그레이션(`sql/000~004`)
- `common/`: TI UART TLV 파서 모듈

## 자동 테스트 실행
```powershell
cd C:\capstone\radar_toolbox_4_20_00_07\capstone\db
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Git 연동 (로컬에서 GitHub `Astinger8/capstone` 푸시)
현재 PC에 Git CLI가 설치되어 있지 않다면 아래로 설치 후 저장소를 연결할 수 있습니다.
```powershell
winget install --id Git.Git -e --source winget
cd C:\capstone\radar_toolbox_4_20_00_07\capstone
git init -b main
git remote add origin https://github.com/Astinger8/capstone.git
git fetch origin
```
