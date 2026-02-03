# SEM Depth Prediction Agent System

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![Samsung AI Challenge 2025](https://img.shields.io/badge/Samsung%20AI%20Challenge-2025-ff6b00.svg)](https://github.com/zzunni/Samsung-AI-Challenge-2025)
[![AI-Co Scientist 3rd Place](https://img.shields.io/badge/AI--Co%20Scientist-3rd%20Place-gold.svg)](#-수상-내역)

> **하이브리드 A2A + MCP 기반 SEM Depth 예측 AI 모델 자동 생성 시스템**  
> 사용자 프롬프트만으로 SEM(주사전자현미경) Depth Prediction용 딥러닝 모델을 자동 설계·생성·검증하는 멀티 에이전트 시스템입니다.

---

## 🏆 수상 내역

| 대회 | 트랙 | 결과 |
|------|------|------|
| **Samsung AI Challenge 2025** | **AI-Co Scientist** | **3위 수상** |

본 프로젝트는 **Samsung AI Challenge 2025**의 **AI-Co Scientist** 부문에서 **3위**를 수상한 작품입니다.  
A2A(Agent-to-Agent)와 MCP(Model Context Protocol)를 결합한 하이브리드 에이전트 아키텍처로, SEM 이미지 기반 Depth 예측 모델의 자동 설계·코드 생성·검증 파이프라인을 구현했습니다.

---

## 📋 목차

- [시스템 개요](#-시스템-개요)
- [주요 기능](#-주요-기능)
- [아키텍처](#-아키텍처)
- [프로젝트 구조](#-프로젝트-구조)
- [Agent 시스템](#-agent-시스템)
- [MCP 클라이언트](#-mcp-클라이언트)
- [시작하기](#-시작하기)
- [환경 변수](#-환경-변수)
- [워크플로우](#-워크플로우)
- [기술 스택](#-기술-스택)
- [성능 및 출력](#-성능-및-출력)
- [참고 문서](#-참고-문서)
- [라이선스](#-라이선스)

---

## 🎯 시스템 개요

### 목적

- **SEM Depth Prediction**용 AI 모델의 **자동 생성**  
- 사용자 **자연어 프롬프트** 기반 동적 코드 생성  
- **Simple / Attention / Ensemble** 등 다중 모델 동시 생성 및 **최적 모델 자동 선택**  
- **실제 데이터 경로** 기반 성능 검증 및 점수 산출  

### 핵심 가치

| 구분 | 설명 |
|------|------|
| **자동화** | 수동 코딩 없이 프롬프트만으로 end-to-end 모델 생성 |
| **최적화** | 3가지 모델 타입 동시 생성 후 검증 점수 기반 최적 모델 선택 |
| **검증** | 실제 SEM 데이터 경로로 테스트 및 성능 점수 산출 |
| **재현성** | 템플릿 기반 코드로 일관된 품질 보장 |
| **확장성** | 새로운 Agent·MCP 클라이언트·모델 타입 추가 용이 |

---

## ✨ 주요 기능

- **다중 모델 비교**: Simple, Attention, Ensemble 3가지 타입을 한 번에 생성하고 검증 점수로 비교  
- **실제 데이터 기반 검증**: SEM/Depth 데이터 경로 자동 탐지 후 생성 코드 실행 및 성능 평가  
- **템플릿 기반 코드 생성**: 고품질 PyTorch 코드 템플릿에 하이퍼파라미터 치환으로 실행 가능한 코드 생성  
- **비동기 파이프라인**: `asyncio` 기반 Agent·MCP 클라이언트로 효율적인 I/O 처리  
- **상태 관리 및 에러 처리**: Agent별 `status`·`results` 관리 및 예외 처리  
- **결과 자동 저장**: 최고 성능 모델 코드, 전체 결과 JSON, 비교 요약 JSON 자동 저장  

---

## 🏗️ 아키텍처

```
┌─────────────────────────────────────────────────────────────────┐
│                    SEM Depth Prediction System                  │
├─────────────────────────────────────────────────────────────────┤
│  User Input (Prompt)  →  Main System  →  Orchestrator Agent       │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│  Agent Layer (A2A)                                               │
│  Data Analyst │ Model Architect │ Code Generator │ Perf. Validator │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│  MCP Layer                                                        │
│  Claude LLM Client │ Scientific Python Client │ Vision Agent      │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│  Template System → Simple / Ensemble / Attention → Output         │
└─────────────────────────────────────────────────────────────────┘
```

- **A2A (Agent-to-Agent)**: Orchestrator가 Data Analyst → Model Architect → Code Generator → Performance Validator 순으로 작업을 위임하고 결과를 수집합니다.  
- **MCP (Model Context Protocol)**: LLM, 과학 연산, 비전 처리를 위한 외부 클라이언트(Claude API, NumPy/OpenCV 등)를 MCP 스타일로 래핑해 에이전트가 사용합니다.

---

## 📁 프로젝트 구조

```
Samsung-AI-Challenge-2025/
├── README.md                           # 프로젝트 소개 (본 문서)
├── AI_Agent_System_Presentation.md     # 상세 발표/설명 자료
├── System_Architecture_Diagram.txt     # 아키텍처 다이어그램
│
├── sem_depth_hybrid_agent/             # 핵심 에이전트 시스템
│   ├── main.py                         # 진입점, SEMDepthPredictionSystem
│   ├── .env.example                    # 환경 변수 예시 (ANTHROPIC_API_KEY 등)
│   ├── .python-version                 # 3.11
│   ├── requirements.txt                # Python 의존성
│   │
│   ├── agents/                         # A2A 에이전트
│   │   ├── base_agent.py               # BaseAgent 추상 클래스
│   │   ├── orchestrator_agent.py       # 워크플로우 조율
│   │   ├── data_analyst_agent.py       # 데이터 경로·구조·품질 분석
│   │   ├── model_architect_agent.py    # 모델 타입·아키텍처·하이퍼파라미터 설계
│   │   ├── code_generator_agent.py     # 템플릿 기반 코드 생성
│   │   └── performance_validator_agent.py  # 생성 코드 실행 및 검증
│   │
│   ├── mcp/external/                   # MCP 스타일 외부 클라이언트
│   │   ├── llm_client.py               # Claude API (Anthropic)
│   │   ├── scientific_python_client.py
│   │   └── vision_agent_client.py
│   │
│   └── generated_models/               # 템플릿 및 생성 결과
│       ├── template_simple.py
│       ├── template_ensemble.py
│       ├── sem_model_simple.py
│       └── sem_model_ensemble.py
│
└── mcp_servers_official/               # (참고) 공식 MCP 서버 예제
```

---

## 🤖 Agent 시스템

모든 에이전트는 `agents/base_agent.py`의 **BaseAgent**를 상속하며, `process()`를 구현하고 `execute()`로 상태 관리 및 실행을 공통 처리합니다.

| Agent | 역할 | 주요 기능 |
|-------|------|------------|
| **Orchestrator** | 워크플로우 조율 | 데이터 분석 → 모델 설계 → 코드 생성 → 검증 순차 호출, 3가지 모델 타입 비교 후 최적 모델 선택 |
| **Data Analyst** | 데이터 분석 | 데이터 경로 탐지, SEM/Depth 구조 분석, 품질 점수, 전처리 제안 |
| **Model Architect** | 모델 설계 | Simple/Attention/Ensemble 아키텍처 및 하이퍼파라미터 결정 |
| **Code Generator** | 코드 생성 | 템플릿 기반 Python 코드 생성, 하이퍼파라미터 치환, 의존성 정리 |
| **Performance Validator** | 성능 검증 | 생성 코드를 실제 데이터 경로로 실행, 타임아웃·복잡도 기반 점수, 개선 제안 |

---

## 🔗 MCP 클라이언트

| 클라이언트 | 용도 | 비고 |
|------------|------|------|
| **ClaudeLLMClient** | 자연어 처리, 코드 분석, JSON 응답 | Anthropic Claude API, `ANTHROPIC_API_KEY` 필요 |
| **ScientificPythonClient** | 데이터 분석, 통계, 하이퍼파라미터 제안, 시각화 | NumPy 등 로컬 연산 |
| **VisionAgentClient** | 이미지 전처리, 품질 분석, 증강 | OpenCV, NumPy |

---

## 🚀 시작하기

### 요구 사항

- **Python**: 3.11 (`.python-version` 기준)  
- **의존성**: `aiohttp`, `numpy`, `opencv-python`, `torch`, `torchvision`, `tqdm`, `matplotlib`, `scikit-learn` 등 (생성 코드 실행 시 필요)

### 설치

```bash
# 저장소 클론
git clone https://github.com/zzunni/Samsung-AI-Challenge-2025.git
cd Samsung-AI-Challenge-2025/sem_depth_hybrid_agent

# 가상환경 생성 및 활성화 (권장)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### 환경 변수 설정

LLM(Claude) 기능 사용 시 `sem_depth_hybrid_agent/` 디렉터리에 `.env` 파일을 두거나, 셸에서 환경 변수를 설정합니다.

```bash
# .env 예시 (sem_depth_hybrid_agent/.env)
ANTHROPIC_API_KEY=your_anthropic_api_key
CLAUDE_MODEL=claude-sonnet-4-20250514   # 선택
```

### 실행

```bash
# 대화형: 프롬프트를 실행 후 입력
python main.py

# 커맨드라인: 프롬프트를 인자로 전달
python main.py "실제 데이터로 최고 성능 SEM 모델 생성"
```

### 실행 결과

- `generated_models/` 아래에 **최고 성능 모델** 코드 파일이 저장됩니다.  
- 동일 런에 **전체 모델 결과** 및 **비교 요약**이 JSON으로 저장됩니다.

---

## ⚙️ 환경 변수

| 변수 | 설명 | 필수 |
|------|------|------|
| `ANTHROPIC_API_KEY` | Anthropic Claude API 키 | LLM 사용 시 권장 |
| `CLAUDE_MODEL` | 사용할 Claude 모델 (기본: `claude-sonnet-4-20250514`) | 선택 |

`.env` 파일을 `sem_depth_hybrid_agent/` 디렉터리에 두고 위 변수를 설정하면 됩니다.

---

## 🔄 워크플로우

1. **사용자** → 프롬프트 입력 (예: "실제 데이터로 최고 성능 SEM 모델 생성")  
2. **Orchestrator** → 워크플로우 시작  
3. **Data Analyst** → 데이터 경로 탐지, 구조·품질 분석  
4. **Model Architect** → 모델 타입별 아키텍처·하이퍼파라미터 설계  
5. **Code Generator** → 템플릿 기반 코드 생성 (Simple / Attention / Ensemble)  
6. **Performance Validator** → 생성 코드 실행, 검증 점수·테스트 결과 산출  
7. **Orchestrator** → 모델별 점수 비교, 최적 모델 선택 및 결과 요약  
8. **Main** → 최고 성능 모델 코드 및 비교 요약 저장  

---

## 🛠️ 기술 스택

- **언어**: Python 3.11  
- **비동기**: `asyncio`, `async/await`  
- **LLM**: Anthropic Claude API (`aiohttp` 기반)  
- **딥러닝/데이터**: PyTorch, NumPy, OpenCV, scikit-learn, Matplotlib  
- **코드 스타일**: 타입 힌트, dataclass·구조화 데이터, 절대 import  

---

## 📊 성능 및 출력

- **모델 타입**: Simple / Attention / Ensemble  
- **검증**: 실제 SEM 데이터 경로(예: `train/` 내 SEM/Depth)로 실행 후 점수 부여  
- **출력**: 최고 점수 모델의 Python 스크립트, 전체 결과 JSON, 비교 요약 JSON  

---

## 📚 참고 문서

- **상세 설계·발표**: [AI_Agent_System_Presentation.md](./AI_Agent_System_Presentation.md)  
- **아키텍처 다이어그램**: [System_Architecture_Diagram.txt](./System_Architecture_Diagram.txt)  

---

## 📄 라이선스

- **버전**: 1.0.0  
- 본 프로젝트는 **Samsung AI Challenge 2025** **AI-Co Scientist** 부문 **3위** 수상 작품이며, A2A + MCP 하이브리드 아키텍처 기반 SEM Depth 예측용 AI 코드 생성 시스템입니다.
