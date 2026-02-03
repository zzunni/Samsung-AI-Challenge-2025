#!/usr/bin/env python3
"""
모델 아키텍처 설계 Agent
"""

from typing import Dict, Any
from .base_agent import BaseAgent


class ModelArchitectAgent(BaseAgent):
    """모델 아키텍처를 설계하는 Agent"""
    
    def __init__(self, llm_client=None, scientific_client=None):
        super().__init__("ModelArchitect", llm_client)
        self.scientific_client = scientific_client
        
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """모델 아키텍처 설계"""
        prompt = input_data.get('prompt', '')
        data_analysis = input_data.get('data_analysis', {})
        
        # 모델 타입 결정
        model_type = self._determine_model_type(prompt, data_analysis)
        
        # 아키텍처 설계
        architecture = self._design_architecture(model_type, data_analysis)
        
        # 하이퍼파라미터 설정
        hyperparameters = self._set_hyperparameters(model_type, data_analysis)
        
        return {
            'model_type': model_type,
            'architecture': architecture,
            'hyperparameters': hyperparameters,
            'optimization_strategy': self._get_optimization_strategy(model_type)
        }
        
    def _determine_model_type(self, prompt: str, data_analysis: Dict[str, Any]) -> str:
        """프롬프트와 데이터 분석을 기반으로 모델 타입 결정"""
        prompt_lower = prompt.lower()
        
        if any(keyword in prompt_lower for keyword in ['앙상블', 'ensemble', '고성능', '최적화']):
            return 'ensemble'
        elif any(keyword in prompt_lower for keyword in ['어텐션', 'attention', 'cbam']):
            return 'attention'
        elif any(keyword in prompt_lower for keyword in ['기본', 'simple', '빠른']):
            return 'simple'
        else:
            # 데이터 크기에 따라 결정
            total_files = data_analysis.get('data_structure', {}).get('total_files', 0)
            if total_files > 1000:
                return 'advanced'
            else:
                return 'simple'
                
    def _design_architecture(self, model_type: str, data_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """모델 아키텍처 설계"""
        architectures = {
            'simple': {
                'name': 'SimpleUNet',
                'layers': ['encoder', 'decoder'],
                'features': [64, 128],
                'attention': False,
                'ensemble': False
            },
            'attention': {
                'name': 'AttentionUNet',
                'layers': ['encoder', 'attention', 'decoder'],
                'features': [64, 128, 256],
                'attention': True,
                'ensemble': False
            },
            'advanced': {
                'name': 'AdvancedUNet',
                'layers': ['encoder', 'bottleneck', 'decoder'],
                'features': [64, 128, 256, 512],
                'attention': True,
                'ensemble': False
            },
            'ensemble': {
                'name': 'EnsembleModel',
                'layers': ['multiple_models', 'ensemble_layer'],
                'features': [64, 128, 256, 512],
                'attention': True,
                'ensemble': True,
                'num_models': 3
            }
        }
        
        return architectures.get(model_type, architectures['simple'])
        
    def _set_hyperparameters(self, model_type: str, data_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """하이퍼파라미터 설정"""
        base_params = {
            'batch_size': 32,
            'learning_rate': 0.001,
            'epochs': 20,
            'optimizer': 'Adam',
            'loss_function': 'MSE',
            'input_size': (72, 48),
            'output_size': (72, 48)
        }
        
        # 모델 타입에 따른 조정
        if model_type == 'ensemble':
            base_params.update({
                'batch_size': 16,  # 앙상블은 메모리 사용량이 많음
                'learning_rate': 0.0005,
                'epochs': 25
            })
        elif model_type == 'simple':
            base_params.update({
                'batch_size': 64,
                'learning_rate': 0.002,
                'epochs': 15
            })
            
        return base_params
        
    def _get_optimization_strategy(self, model_type: str) -> Dict[str, Any]:
        """최적화 전략 설정"""
        strategies = {
            'simple': {
                'data_augmentation': False,
                'mixed_precision': False,
                'gradient_clipping': False,
                'early_stopping': True
            },
            'attention': {
                'data_augmentation': True,
                'mixed_precision': True,
                'gradient_clipping': True,
                'early_stopping': True
            },
            'advanced': {
                'data_augmentation': True,
                'mixed_precision': True,
                'gradient_clipping': True,
                'early_stopping': True,
                'learning_rate_scheduler': True
            },
            'ensemble': {
                'data_augmentation': True,
                'mixed_precision': True,
                'gradient_clipping': True,
                'early_stopping': True,
                'learning_rate_scheduler': True,
                'model_ensemble': True
            }
        }
        
        return strategies.get(model_type, strategies['simple'])

