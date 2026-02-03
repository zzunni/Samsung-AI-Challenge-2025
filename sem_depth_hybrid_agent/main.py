#!/usr/bin/env python3
"""
🚀 A2A + MCP 하이브리드 SEM Depth Prediction Agent 시스템

Agent와 MCP가 유기적으로 동작하여 동적으로 코드를 생성하는 시스템
- 데이터 분석 Agent
- 모델 코드 생성 Agent  
- 평가 Agent
- MCP 도구 연동
"""

import asyncio
import os
import sys
from pathlib import Path
from typing import Dict, Any
import json
from datetime import datetime

# Agent 시스템
from agents.data_analyst_agent import DataAnalystAgent
from agents.model_architect_agent import ModelArchitectAgent
from agents.code_generator_agent import CodeGeneratorAgent
from agents.performance_validator_agent import PerformanceValidatorAgent
from agents.orchestrator_agent import OrchestratorAgent

# MCP 시스템
from mcp.external.llm_client import ClaudeLLMClient
from mcp.external.scientific_python_client import ScientificPythonClient
from mcp.external.vision_agent_client import VisionAgentClient


class SEMDepthPredictionSystem:
    """SEM Depth Prediction을 위한 통합 시스템"""
    
    def __init__(self):
        self.agents = {}
        self.mcp_clients = {}
        self.orchestrator = None
        self.workflow_state = {}
        
    async def initialize(self):
        """시스템 초기화"""
        print("🚀 SEM Depth Prediction 시스템 초기화 중...")
        
        # MCP 클라이언트 초기화
        await self._initialize_mcp_clients()
        
        # Agent 초기화
        await self._initialize_agents()
        
        # Orchestrator 초기화
        self.orchestrator = OrchestratorAgent(self.agents, self.mcp_clients)
        
        print("✅ 시스템 초기화 완료")
        
    async def _initialize_mcp_clients(self):
        """MCP 클라이언트 초기화"""
        print("📡 MCP 클라이언트 초기화...")
        
        # LLM 클라이언트
        self.mcp_clients['llm'] = ClaudeLLMClient()
        await self.mcp_clients['llm'].connect()
        
        # Scientific Python 클라이언트
        self.mcp_clients['scientific'] = ScientificPythonClient()
        await self.mcp_clients['scientific'].connect()
        
        # Vision Agent 클라이언트
        self.mcp_clients['vision'] = VisionAgentClient()
        await self.mcp_clients['vision'].connect()
        
        print("✅ MCP 클라이언트 초기화 완료")
        
    async def _initialize_agents(self):
        """Agent 초기화"""
        print("🤖 Agent 초기화...")
        
        # 데이터 분석 Agent
        self.agents['data_analyst'] = DataAnalystAgent(
            llm_client=self.mcp_clients['llm'],
            scientific_client=self.mcp_clients['scientific']
        )
        
        # 모델 아키텍처 Agent
        self.agents['model_architect'] = ModelArchitectAgent(
            llm_client=self.mcp_clients['llm'],
            scientific_client=self.mcp_clients['scientific']
        )
        
        # 코드 생성 Agent
        self.agents['code_generator'] = CodeGeneratorAgent(
            llm_client=self.mcp_clients['llm'],
            scientific_client=self.mcp_clients['scientific']
        )
        
        # 성능 검증 Agent
        self.agents['performance_validator'] = PerformanceValidatorAgent(
            llm_client=self.mcp_clients['llm'],
            scientific_client=self.mcp_clients['scientific']
        )
        
        print("✅ Agent 초기화 완료")
        
    async def process_request(self, prompt: str) -> Dict[str, Any]:
        """사용자 요청 처리"""
        print(f"📝 요청 처리: {prompt}")
        
        # Orchestrator를 통한 전체 워크플로우 실행
        result = await self.orchestrator.execute({'prompt': prompt})
        
        return result
        
    async def save_result(self, result: Dict[str, Any]) -> str:
        """결과 저장 - 최고 성능 모델 선택"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("generated_models")
        output_dir.mkdir(exist_ok=True)
        
        # 최고 성능 모델 선택
        best_model = result.get('best_model', {})
        comparison_summary = result.get('comparison_summary', {})
        
        if best_model:
            # 최고 성능 모델 코드 저장
            code_generation = best_model.get('code_generation', {})
            code = code_generation.get('code', '')
            model_type = best_model.get('model_type', 'unknown')
            
            file_name = f"best_sem_model_{model_type}_{timestamp}.py"
            code_file = output_dir / file_name
            
            with open(code_file, 'w', encoding='utf-8') as f:
                f.write(code)
            
            print(f"🏆 최고 성능 모델 저장:")
            print(f"   모델 타입: {model_type}")
            print(f"   검증 점수: {best_model.get('validation', {}).get('validation_score', 0):.2f}")
            print(f"   코드 파일: {code_file}")
            
            # 모든 모델 결과 저장
            all_models_file = output_dir / f"all_models_{timestamp}.json"
            with open(all_models_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            # 비교 요약 저장
            summary_file = output_dir / f"comparison_summary_{timestamp}.json"
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(comparison_summary, f, indent=2, ensure_ascii=False)
            
            print(f"📊 비교 결과 저장:")
            print(f"   전체 모델: {all_models_file}")
            print(f"   비교 요약: {summary_file}")
            
            return str(code_file)
        else:
            print("❌ 최고 성능 모델을 찾을 수 없습니다.")
            return None
        
    async def cleanup(self):
        """리소스 정리"""
        print("🧹 리소스 정리 중...")
        
        for client in self.mcp_clients.values():
            if hasattr(client, 'disconnect'):
                await client.disconnect()
                
        print("✅ 리소스 정리 완료")


async def main():
    """메인 함수"""
    try:
        # 시스템 초기화
        system = SEMDepthPredictionSystem()
        await system.initialize()
        
        # 사용자 프롬프트 입력
        if len(sys.argv) > 1:
            prompt = " ".join(sys.argv[1:])
        else:
            prompt = input("📝 원하는 모델을 설명해주세요: ").strip()
            
        if not prompt:
            print("❌ 프롬프트가 비어있습니다.")
            return
            
        # 요청 처리
        result = await system.process_request(prompt)
        
        # 결과 저장
        code_file = await system.save_result(result)
        
        print("\n" + "="*60)
        print("🎉 SEM Depth Prediction 모델 생성 완료!")
        print("="*60)
        print(f"📁 생성된 파일: {code_file}")
        print(f"🚀 실행 방법: python {code_file}")
        
        # 검증 결과 출력
        best_model = result.get('best_model', {})
        comparison_summary = result.get('comparison_summary', {})
        
        if best_model:
            validation = best_model.get('validation', {})
            print(f"\n📊 최고 성능 모델 검증 결과:")
            print(f"   모델 타입: {best_model.get('model_type', 'unknown')}")
            print(f"   검증 점수: {validation.get('validation_score', 0):.2f}")
            print(f"   성능 예측: {validation.get('performance_prediction', {})}")
            
            # 테스트 결과
            test_results = validation.get('test_results', {})
            if test_results.get('test_successful', False):
                print(f"   테스트 상태: ✅ 성공")
            else:
                print(f"   테스트 상태: ❌ 실패")
                if test_results.get('error'):
                    print(f"   오류: {test_results['error']}")
        
        if comparison_summary:
            print(f"\n📈 모델 비교 요약:")
            print(f"   총 모델 수: {comparison_summary.get('total_models', 0)}")
            print(f"   성공한 테스트: {comparison_summary.get('successful_tests', 0)}")
            print(f"   실패한 테스트: {comparison_summary.get('failed_tests', 0)}")
            
            model_scores = comparison_summary.get('model_scores', {})
            if model_scores:
                print(f"   모델별 점수:")
                for model_type, score in model_scores.items():
                    print(f"     {model_type}: {score:.2f}")
            
            recommendations = comparison_summary.get('recommendations', [])
            if recommendations:
                print(f"   추천사항:")
                for rec in recommendations:
                    print(f"     - {rec}")
        
        # 리소스 정리
        await system.cleanup()
            
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())