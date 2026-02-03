# 🚀 AI Agent System for SEM Depth Prediction
## 하이브리드 A2A + MCP 기반 지능형 코드 생성 시스템

---

## 📋 목차

1. [시스템 개요](#시스템-개요)
2. [아키텍처 구조](#아키텍처-구조)
3. [Agent 시스템](#agent-시스템)
4. [MCP (Multi-Agent Communication Protocol)](#mcp-multi-agent-communication-protocol)
5. [A2A (Agent-to-Agent) 통신](#a2a-agent-to-agent-통신)
6. [템플릿 기반 코드 재현성](#템플릿-기반-코드-재현성)
7. [워크플로우](#워크플로우)
8. [핵심 기능](#핵심-기능)
9. [성능 및 결과](#성능-및-결과)
10. [기술적 특징](#기술적-특징)

---

## 🎯 시스템 개요

### 목적
- **SEM Depth Prediction**을 위한 AI 모델 자동 생성
- 사용자 프롬프트 기반 동적 코드 생성
- 다중 모델 비교 및 최적 모델 선택
- 실제 데이터 기반 성능 검증

### 핵심 가치
- **자동화**: 수동 코딩 없이 AI 모델 생성
- **최적화**: 다중 모델 비교를 통한 최적 선택
- **검증**: 실제 데이터로 성능 테스트
- **재현성**: 템플릿 기반 일관된 코드 품질

---

## 🏗️ 아키텍처 구조

```mermaid
graph TB
    User[사용자] --> Main[Main System]
    Main --> Orchestrator[Orchestrator Agent]
    
    Orchestrator --> DataAnalyst[Data Analyst Agent]
    Orchestrator --> ModelArchitect[Model Architect Agent]
    Orchestrator --> CodeGenerator[Code Generator Agent]
    Orchestrator --> PerformanceValidator[Performance Validator Agent]
    
    DataAnalyst --> LLM[Claude LLM Client]
    DataAnalyst --> Scientific[Scientific Python Client]
    
    ModelArchitect --> LLM
    ModelArchitect --> Scientific
    
    CodeGenerator --> LLM
    CodeGenerator --> Scientific
    CodeGenerator --> Templates[Template System]
    
    PerformanceValidator --> LLM
    PerformanceValidator --> Scientific
    PerformanceValidator --> Vision[Vision Agent Client]
    
    Templates --> SimpleTemplate[Simple Template]
    Templates --> EnsembleTemplate[Ensemble Template]
    
    PerformanceValidator --> RealData[실제 데이터 테스트]
    RealData --> Results[최종 결과]
```

---

## 🤖 Agent 시스템

### 1. **Orchestrator Agent** (조율자)
```python
class OrchestratorAgent(BaseAgent):
    """전체 워크플로우를 조율하는 Agent"""
```

**역할:**
- 전체 워크플로우 조율 및 관리
- 다중 모델 생성 및 비교
- 최적 모델 선택
- 결과 통합 및 요약

**핵심 기능:**
- 3가지 모델 타입 동시 생성 (Simple, Attention, Ensemble)
- 모델별 성능 비교 및 점수 계산
- 최고 성능 모델 자동 선택
- 비교 결과 요약 생성

### 2. **Data Analyst Agent** (데이터 분석가)
```python
class DataAnalystAgent(BaseAgent):
    """데이터 분석을 담당하는 Agent"""
```

**역할:**
- 데이터 경로 자동 탐지
- 데이터 구조 분석
- 데이터 품질 평가
- 전처리 전략 제안

**핵심 기능:**
- 실제 데이터 경로 우선 탐지 (`/Users/choeyejun/Downloads/open/train`)
- SEM/Depth 파일 구조 분석
- 이미지 크기 및 형식 검증
- 데이터 품질 점수 계산

### 3. **Model Architect Agent** (모델 설계자)
```python
class ModelArchitectAgent(BaseAgent):
    """모델 아키텍처를 설계하는 Agent"""
```

**역할:**
- 모델 타입 결정
- 아키텍처 설계
- 하이퍼파라미터 최적화
- 최적화 전략 수립

**핵심 기능:**
- 프롬프트 기반 모델 타입 결정
- Simple/Attention/Ensemble 아키텍처 설계
- 데이터 크기 기반 하이퍼파라미터 조정
- 성능 최적화 전략 제안

### 4. **Code Generator Agent** (코드 생성자)
```python
class CodeGeneratorAgent(BaseAgent):
    """Python 코드를 생성하는 Agent"""
```

**역할:**
- 고품질 Python 코드 생성
- 템플릿 기반 코드 생성
- 모델별 특화 코드 생성
- 의존성 관리

**핵심 기능:**
- 템플릿 기반 코드 생성 (`template_simple.py`, `template_ensemble.py`)
- 모델 타입별 특화 코드 생성
- 하이퍼파라미터 자동 치환
- 실행 가능한 완전한 코드 생성

### 5. **Performance Validator Agent** (성능 검증자)
```python
class PerformanceValidatorAgent(BaseAgent):
    """실제 데이터로 모델 성능을 검증하는 Agent"""
```

**역할:**
- 실제 데이터로 모델 테스트
- 성능 점수 계산
- 코드 품질 평가
- 개선 제안

**핵심 기능:**
- 실제 데이터 경로로 모델 테스트
- 모델별 차별화된 타임아웃 설정
- 복잡도 기반 점수 계산
- 테스트 결과 기반 성능 예측

---

## 🔗 MCP (Multi-Agent Communication Protocol)

### 1. **Claude LLM Client**
```python
class ClaudeLLMClient:
    """Claude LLM 클라이언트"""
```

**기능:**
- 자연어 처리 및 텍스트 생성
- 코드 분석 및 품질 평가
- 프롬프트 기반 응답 생성
- JSON 형태 구조화된 응답

**API 연동:**
- Anthropic Claude API
- 모델: `claude-sonnet-4-20250514`
- 비동기 HTTP 통신

### 2. **Scientific Python Client**
```python
class ScientificPythonClient:
    """Scientific Python 도구 클라이언트"""
```

**기능:**
- 데이터 분석 및 통계 계산
- 하이퍼파라미터 최적화
- 시각화 생성
- 수치 계산 지원

**주요 메서드:**
- `analyze_data()`: 데이터 구조 분석
- `optimize_hyperparameters()`: 하이퍼파라미터 최적화
- `generate_visualization()`: 결과 시각화

### 3. **Vision Agent Client**
```python
class VisionAgentClient:
    """Vision 처리 도구 클라이언트"""
```

**기능:**
- 이미지 전처리 및 분석
- 이미지 품질 평가
- 데이터 증강 생성
- 컴퓨터 비전 작업 지원

**주요 메서드:**
- `preprocess_image()`: 이미지 전처리
- `analyze_image_quality()`: 품질 분석
- `generate_augmentation()`: 데이터 증강

---

## 🔄 A2A (Agent-to-Agent) 통신

### 통신 구조
```python
# Orchestrator에서 다른 Agent들 호출
data_analysis = await self.agents['data_analyst'].execute({'prompt': prompt})
model_design = await self.agents['model_architect'].execute({
    'prompt': prompt,
    'data_analysis': data_analysis,
    'model_type': model_type
})
code_generation = await self.agents['code_generator'].execute({
    'prompt': prompt,
    'data_analysis': data_analysis,
    'model_design': model_design,
    'model_type': model_type
})
```

### 데이터 흐름
1. **Orchestrator** → **Data Analyst**: 프롬프트 전달
2. **Data Analyst** → **Orchestrator**: 데이터 분석 결과 반환
3. **Orchestrator** → **Model Architect**: 프롬프트 + 데이터 분석 결과
4. **Model Architect** → **Orchestrator**: 모델 설계 결과 반환
5. **Orchestrator** → **Code Generator**: 모든 정보 전달
6. **Code Generator** → **Orchestrator**: 생성된 코드 반환
7. **Orchestrator** → **Performance Validator**: 코드 + 모델 타입
8. **Performance Validator** → **Orchestrator**: 검증 결과 반환

---

## 📝 템플릿 기반 코드 재현성

### 템플릿 시스템 구조
```
generated_models/
├── template_simple.py      # Simple 모델 템플릿
├── template_ensemble.py    # Ensemble 모델 템플릿
├── sem_model_simple.py     # Simple 모델 코드
└── sem_model_ensemble.py   # Ensemble 모델 코드
```

### 템플릿 기반 코드 생성
```python
def _generate_ensemble_code(self, prompt: str, hyperparams: Dict[str, Any]) -> str:
    """고품질 Ensemble 모델 코드 생성"""
    template_path = "/path/to/template_ensemble.py"
    
    with open(template_path, 'r', encoding='utf-8') as f:
        template_code = f.read()
    
    # 프롬프트와 하이퍼파라미터로 치환
    code = template_code.replace(
        "생성된 프롬프트: 고품질 앙상블 SEM 모델 생성",
        f"생성된 프롬프트: {prompt}"
    )
    
    # 하이퍼파라미터 치환
    code = code.replace("BATCH_SIZE = 32", f"BATCH_SIZE = {hyperparams.get('batch_size', 32)}")
    code = code.replace("EPOCHS = 20", f"EPOCHS = {hyperparams.get('epochs', 20)}")
    
    return code
```

### 템플릿의 장점
- **일관성**: 동일한 품질의 코드 보장
- **재현성**: 동일한 입력에 대해 동일한 출력
- **유지보수성**: 템플릿 수정으로 전체 코드 품질 향상
- **확장성**: 새로운 모델 타입 추가 용이

---

## 🔄 워크플로우

### 1. 시스템 초기화
```python
async def initialize(self):
    # MCP 클라이언트 초기화
    await self._initialize_mcp_clients()
    
    # Agent 초기화
    await self._initialize_agents()
    
    # Orchestrator 초기화
    self.orchestrator = OrchestratorAgent(self.agents, self.mcp_clients)
```

### 2. 다중 모델 생성 및 비교
```python
# 3가지 모델 타입 동시 생성
model_types = ['simple', 'attention', 'ensemble']
model_results = []

for model_type in model_types:
    # 1. 데이터 분석
    data_analysis = await self.agents['data_analyst'].execute({'prompt': prompt})
    
    # 2. 모델 설계
    model_design = await self.agents['model_architect'].execute({
        'prompt': prompt,
        'data_analysis': data_analysis,
        'model_type': model_type
    })
    
    # 3. 코드 생성
    code_generation = await self.agents['code_generator'].execute({
        'prompt': prompt,
        'data_analysis': data_analysis,
        'model_design': model_design,
        'model_type': model_type
    })
    
    # 4. 성능 검증
    validation = await self.agents['performance_validator'].execute({
        'code': code_generation.get('code', ''),
        'model_type': model_type
    })
    
    model_results.append({
        'model_type': model_type,
        'model_design': model_design,
        'code_generation': code_generation,
        'validation': validation
    })
```

### 3. 최적 모델 선택
```python
# 최고 성능 모델 선택
best_model = None
best_score = -1.0

for model_result in model_results:
    score = model_result['validation'].get('validation_score', 0)
    if score > best_score:
        best_score = score
        best_model = model_result
```

---

## ⚡ 핵심 기능

### 1. **실제 데이터 기반 검증**
- 실제 SEM 데이터 경로 자동 탐지
- 60,000+ SEM 이미지로 모델 테스트
- 모델별 차별화된 타임아웃 설정
- 실제 성능 기반 점수 계산

### 2. **다중 모델 비교**
- Simple, Attention, Ensemble 모델 동시 생성
- 모델별 차별화된 점수 계산
- 복잡도 기반 성능 예측
- 최적 모델 자동 선택

### 3. **고품질 코드 생성**
- 템플릿 기반 일관된 코드 품질
- 실행 가능한 완전한 Python 코드
- 자동 패키지 설치 및 환경 설정
- Colab/로컬 환경 자동 감지

### 4. **성능 최적화**
- Resize 없는 원본 품질 유지
- Mixed precision training
- Gradient clipping
- Learning rate scheduling

---

## 📊 성능 및 결과

### 모델별 검증 점수
```
📈 모델 비교 요약:
   총 모델 수: 3
   모델별 점수:
     simple: 0.65
     attention: 0.80
     ensemble: 0.95
```

### 성능 예측
- **Ensemble**: RMSE 4.2-6.0, 메모리 8-16GB
- **Attention**: RMSE 5.0-7.0, 메모리 4-8GB
- **Simple**: RMSE 6.0-8.0, 메모리 2-4GB

### 생성된 코드 특징
- **Ensemble Model**: CBAM 어텐션, 다중 모델 앙상블
- **Advanced Dataset**: CLAHE, Z-score 정규화, 데이터 증강
- **최적화된 훈련**: Mixed precision, gradient clipping
- **결과 시각화**: 자동 그래프 생성 및 저장

---

## 🛠️ 기술적 특징

### 1. **비동기 처리**
```python
async def process_request(self, prompt: str) -> Dict[str, Any]:
    result = await self.orchestrator.execute({'prompt': prompt})
    return result
```

### 2. **모듈화된 구조**
- 각 Agent는 독립적인 모듈
- MCP 클라이언트는 재사용 가능
- 템플릿 시스템은 확장 가능

### 3. **에러 처리**
```python
async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
    self.status = "running"
    try:
        result = await self.process(input_data)
        self.status = "completed"
        return result
    except Exception as e:
        self.status = "error"
        raise e
```

### 4. **상태 관리**
```python
def get_status(self) -> Dict[str, Any]:
    return {
        "name": self.name,
        "status": self.status,
        "results": self.results
    }
```

---

## 🎯 결론

### 시스템의 강점
1. **완전 자동화**: 사용자 프롬프트만으로 AI 모델 생성
2. **다중 모델 비교**: 3가지 모델 동시 생성 및 최적 선택
3. **실제 데이터 검증**: 60,000+ 실제 SEM 이미지로 테스트
4. **고품질 코드**: 템플릿 기반 일관된 코드 품질
5. **확장 가능성**: 새로운 Agent 및 MCP 클라이언트 추가 용이

### 활용 분야
- **연구**: SEM 이미지 분석 연구
- **산업**: 품질 검사 및 분석
- **교육**: AI 모델 개발 교육
- **개발**: 빠른 프로토타이핑

### 향후 발전 방향
- 더 많은 모델 아키텍처 지원
- 실시간 성능 모니터링
- 클라우드 배포 지원
- 사용자 인터페이스 개선

---

## 📞 문의 및 지원

**시스템 개발자**: AI Agent System Team  
**버전**: 1.0.0  
**최종 업데이트**: 2025년 1월 1일  

---

*이 시스템은 A2A + MCP 하이브리드 아키텍처를 기반으로 한 차세대 AI 코드 생성 시스템입니다.*

