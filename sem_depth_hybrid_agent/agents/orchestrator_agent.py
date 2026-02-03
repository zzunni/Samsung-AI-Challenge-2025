#!/usr/bin/env python3
"""
오케스트레이터 Agent
"""

from typing import Dict, Any
from .base_agent import BaseAgent


class OrchestratorAgent(BaseAgent):
    """전체 워크플로우를 조율하는 Agent"""
    
    def __init__(self, agents: Dict[str, Any], mcp_clients: Dict[str, Any]):
        super().__init__("Orchestrator")
        self.agents = agents
        self.mcp_clients = mcp_clients
        
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """전체 워크플로우 조율 - 여러 모델 생성 및 비교"""
        prompt = input_data.get('prompt', '')
        
        print(f"🚀 다중 모델 생성 및 비교 시작: {prompt}")
        
        # 1. 데이터 분석
        data_analysis = await self.agents['data_analyst'].execute({'prompt': prompt})
        
        # 2. 여러 모델 타입 생성
        model_types = ['simple', 'attention', 'ensemble']
        model_results = []
        
        for model_type in model_types:
            print(f"\n📊 {model_type} 모델 생성 중...")
            
            # 모델 아키텍처 설계
            model_design = await self.agents['model_architect'].execute({
                'prompt': prompt,
                'data_analysis': data_analysis,
                'model_type': model_type
            })
            
            # 코드 생성
            code_generation = await self.agents['code_generator'].execute({
                'prompt': prompt,
                'data_analysis': data_analysis,
                'model_design': model_design,
                'model_type': model_type
            })
            
            # 성능 검증 (실제 데이터로 테스트)
            validation = await self.agents['performance_validator'].execute({
                'code': code_generation.get('code', ''),
                'model_type': model_type
            })
            
            model_result = {
                'model_type': model_type,
                'model_design': model_design,
                'code_generation': code_generation,
                'validation': validation
            }
            
            model_results.append(model_result)
            
            print(f"✅ {model_type} 모델 완료 - 검증 점수: {validation.get('validation_score', 0):.2f}")
        
        # 3. 최고 성능 모델 선택
        best_model = self._select_best_model(model_results)
        
        print(f"\n🏆 최고 성능 모델 선택: {best_model['model_type']}")
        print(f"   검증 점수: {best_model['validation']['validation_score']:.2f}")
        
        return {
            'prompt': prompt,
            'data_analysis': data_analysis,
            'model_results': model_results,
            'best_model': best_model,
            'comparison_summary': self._create_comparison_summary(model_results)
        }
        
    def _select_best_model(self, model_results: list) -> Dict[str, Any]:
        """최고 성능 모델 선택"""
        best_model = None
        best_score = -1
        
        for model_result in model_results:
            validation_score = model_result['validation'].get('validation_score', 0)
            test_successful = model_result['validation'].get('test_results', {}).get('test_successful', False)
            
            # 테스트 성공한 모델 중에서 가장 높은 점수 선택
            if test_successful and validation_score > best_score:
                best_score = validation_score
                best_model = model_result
        
        # 테스트 성공한 모델이 없으면 검증 점수만으로 선택
        if best_model is None:
            for model_result in model_results:
                validation_score = model_result['validation'].get('validation_score', 0)
                if validation_score > best_score:
                    best_score = validation_score
                    best_model = model_result
        
        return best_model
        
    def _create_comparison_summary(self, model_results: list) -> Dict[str, Any]:
        """모델 비교 요약 생성"""
        summary = {
            'total_models': len(model_results),
            'successful_tests': 0,
            'failed_tests': 0,
            'model_scores': {},
            'recommendations': []
        }
        
        for model_result in model_results:
            model_type = model_result['model_type']
            validation = model_result['validation']
            test_results = validation.get('test_results', {})
            
            score = validation.get('validation_score', 0)
            summary['model_scores'][model_type] = score
            
            if test_results.get('test_successful', False):
                summary['successful_tests'] += 1
            else:
                summary['failed_tests'] += 1
        
        # 추천사항 생성
        if summary['successful_tests'] > 0:
            best_model_type = max(summary['model_scores'], key=summary['model_scores'].get)
            summary['recommendations'].append(f"{best_model_type} 모델이 가장 우수한 성능을 보였습니다.")
        else:
            summary['recommendations'].append("모든 모델 테스트가 실패했습니다. 코드 수정이 필요합니다.")
        
        return summary
