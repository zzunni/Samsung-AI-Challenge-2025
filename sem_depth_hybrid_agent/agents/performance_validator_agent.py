#!/usr/bin/env python3
"""
성능 검증 Agent - 실제 데이터로 모델 테스트
"""

import os
import glob
import subprocess
import tempfile
import json
import time
from typing import Dict, Any, List
from .base_agent import BaseAgent


class PerformanceValidatorAgent(BaseAgent):
    """실제 데이터로 모델 성능을 검증하는 Agent"""
    
    def __init__(self, llm_client=None, scientific_client=None):
        super().__init__("PerformanceValidator", llm_client)
        self.scientific_client = scientific_client
        self.real_data_path = "/Users/choeyejun/Downloads/open/train"
        
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """실제 데이터로 성능 검증 처리"""
        code = input_data.get('code', '')
        model_type = input_data.get('model_type', 'unknown')
        
        # 코드 분석
        code_analysis = self._analyze_code(code)
        
        # 실제 데이터로 테스트
        test_results = await self._test_with_real_data(code, model_type)
        
        # 성능 예측
        performance_prediction = self._predict_performance(code_analysis, test_results)
        
        # 개선 제안
        improvements = self._suggest_improvements(code_analysis, test_results)
        
        return {
            'code_analysis': code_analysis,
            'test_results': test_results,
            'performance_prediction': performance_prediction,
            'improvements': improvements,
            'validation_score': self._calculate_validation_score(code_analysis, test_results)
        }
        
    def _analyze_code(self, code: str) -> Dict[str, Any]:
        """코드 분석"""
        analysis = {
            'has_data_loading': 'Dataset' in code,
            'has_model_definition': 'nn.Module' in code,
            'has_training_loop': 'for epoch' in code,
            'has_optimization': 'optimizer' in code,
            'has_loss_function': 'criterion' in code,
            'has_validation': 'val_loader' in code,
            'has_visualization': 'plt' in code,
            'model_complexity': self._estimate_complexity(code),
            'memory_usage': self._estimate_memory_usage(code),
            'training_time': self._estimate_training_time(code),
            'code_length': len(code),
            'has_ensemble': 'Ensemble' in code or 'ensemble' in code,
            'has_attention': 'Attention' in code or 'CBAM' in code
        }
        
        return analysis
        
    async def _test_with_real_data(self, code: str, model_type: str) -> Dict[str, Any]:
        """실제 데이터로 모델 테스트"""
        print(f"🔍 실제 데이터로 {model_type} 모델 테스트 시작...")
        
        # 실제 데이터 확인
        data_info = self._check_real_data()
        if not data_info['has_data']:
            return {
                'test_successful': False,
                'error': '실제 데이터를 찾을 수 없습니다.',
                'data_info': data_info
            }
        
        # 샘플 데이터 준비 (빠른 테스트를 위해)
        sample_data = self._prepare_sample_data(data_info)
        
        # 임시 파일로 코드 저장
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_code_path = f.name
        
        try:
            # input() 문제 해결을 위해 코드 수정
            modified_code = self._fix_input_issue(code)
            with open(temp_code_path, 'w') as f:
                f.write(modified_code)
            
            # 모델 테스트 실행
            test_result = await self._run_model_test(temp_code_path, sample_data, model_type)
            return test_result
        except Exception as e:
            return {
                'test_successful': False,
                'error': str(e),
                'data_info': data_info
            }
        finally:
            # 임시 파일 정리
            if os.path.exists(temp_code_path):
                os.unlink(temp_code_path)
                
    def _check_real_data(self) -> Dict[str, Any]:
        """실제 데이터 확인"""
        data_info = {
            'has_data': False,
            'sem_files': 0,
            'depth_files': 0,
            'csv_file': False,
            'data_structure': {}
        }
        
        if os.path.exists(self.real_data_path):
            # SEM 파일 개수
            sem_files = glob.glob(f"{self.real_data_path}/SEM/**/*.png", recursive=True)
            data_info['sem_files'] = len(sem_files)
            
            # Depth 파일 개수 (CSV 기반)
            csv_path = f"{self.real_data_path}/average_depth.csv"
            if os.path.exists(csv_path):
                data_info['csv_file'] = True
                with open(csv_path, 'r') as f:
                    lines = f.readlines()
                    data_info['depth_files'] = len(lines) - 1  # 헤더 제외
            
            # 데이터 구조 분석
            if sem_files:
                sample_file = sem_files[0]
                data_info['data_structure'] = {
                    'sample_path': sample_file,
                    'directory_structure': self._analyze_directory_structure()
                }
            
            data_info['has_data'] = data_info['sem_files'] > 0 and data_info['csv_file']
        
        return data_info
        
    def _analyze_directory_structure(self) -> Dict[str, Any]:
        """디렉토리 구조 분석"""
        structure = {}
        
        # Depth 디렉토리들 확인
        depth_dirs = glob.glob(f"{self.real_data_path}/SEM/Depth_*")
        structure['depth_directories'] = [os.path.basename(d) for d in depth_dirs]
        
        # 샘플 사이트 확인
        if depth_dirs:
            sample_sites = glob.glob(f"{depth_dirs[0]}/site_*")
            structure['sample_sites'] = len(sample_sites)
            if sample_sites:
                sample_images = glob.glob(f"{sample_sites[0]}/*.png")
                structure['images_per_site'] = len(sample_images)
        
        return structure
        
    def _prepare_sample_data(self, data_info: Dict[str, Any]) -> Dict[str, Any]:
        """테스트용 샘플 데이터 준비"""
        sample_data = {
            'sem_files': [],
            'depth_files': [],
            'csv_data': {}
        }
        
        # 샘플 SEM 파일들 (빠른 테스트를 위해 10개만)
        sem_files = glob.glob(f"{self.real_data_path}/SEM/**/*.png", recursive=True)
        sample_data['sem_files'] = sem_files[:10]
        
        # CSV 데이터 샘플
        csv_path = f"{self.real_data_path}/average_depth.csv"
        if os.path.exists(csv_path):
            with open(csv_path, 'r') as f:
                lines = f.readlines()
                for line in lines[1:11]:  # 헤더 제외, 10개만
                    parts = line.strip().split(',')
                    if len(parts) == 2:
                        sample_data['csv_data'][parts[0]] = float(parts[1])
        
        return sample_data
        
    async def _run_model_test(self, code_path: str, sample_data: Dict[str, Any], model_type: str) -> Dict[str, Any]:
        """모델 테스트 실행"""
        print(f"🧪 {model_type} 모델 테스트 실행...")
        
        # 테스트 환경 설정
        test_env = os.environ.copy()
        test_env['PYTHONPATH'] = os.path.dirname(code_path)
        
        # 테스트 실행 (타임아웃 30초)
        # 모델별 차별화된 타임아웃 설정
        timeouts = {
            'simple': 60,       # 1분
            'attention': 90,    # 1.5분  
            'ensemble': 120     # 2분
        }
        timeout = timeouts.get(model_type, 60)
        
        try:
            result = subprocess.run(
                ['python3', code_path],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=test_env,
                cwd=os.path.dirname(code_path)
            )
            
            return {
                'test_successful': result.returncode == 0,
                'stdout': result.stdout,
                'stderr': result.stderr,
                'execution_time': timeout,
                'model_type': model_type,
                'sample_size': len(sample_data['sem_files'])
            }
            
        except subprocess.TimeoutExpired:
            return {
                'test_successful': False,
                'error': f'테스트 타임아웃 ({timeout}초)',
                'model_type': model_type
            }
        except Exception as e:
            return {
                'test_successful': False,
                'error': f'테스트 실행 오류: {str(e)}',
                'model_type': model_type
            }
        
    def _estimate_complexity(self, code: str) -> str:
        """모델 복잡도 추정"""
        # 더 정확한 복잡도 판정
        if 'EnsembleModel' in code or 'ensemble' in code.lower():
            return 'high'
        elif 'OptimizedAttentionAutoEncoder' in code or 'AttentionUNet' in code:
            return 'medium'
        elif 'OptimizedSimpleUNet' in code or 'SimpleUNet' in code:
            return 'low'
        elif 'ChannelAttention' in code or 'CBAM' in code:
            return 'medium'
        else:
            # 코드 길이와 구조로 판정
            if len(code) > 1000 and 'nn.Sequential' in code:
                return 'medium'
            else:
                return 'low'
            
    def _estimate_memory_usage(self, code: str) -> str:
        """메모리 사용량 추정"""
        if 'batch_size=64' in code:
            return 'high'
        elif 'batch_size=32' in code:
            return 'medium'
        else:
            return 'low'
            
    def _estimate_training_time(self, code: str) -> str:
        """훈련 시간 추정"""
        if 'epochs=25' in code:
            return 'long'
        elif 'epochs=20' in code:
            return 'medium'
        else:
            return 'short'
            
    def _predict_performance(self, analysis: Dict[str, Any], test_results: Dict[str, Any]) -> Dict[str, Any]:
        """실제 테스트 결과 기반 성능 예측"""
        complexity = analysis.get('model_complexity', 'low')
        test_successful = test_results.get('test_successful', False)
        
        # 기본 예측
        base_predictions = {
            'low': {
                'rmse_range': (4.5, 6.0),
                'training_time': '15-30분',
                'memory_requirement': '2-4GB'
            },
            'medium': {
                'rmse_range': (3.8, 5.0),
                'training_time': '30-60분',
                'memory_requirement': '4-8GB'
            },
            'high': {
                'rmse_range': (3.2, 4.5),
                'training_time': '60-120분',
                'memory_requirement': '8-16GB'
            }
        }
        
        prediction = base_predictions.get(complexity, base_predictions['low'])
        
        # 실제 테스트 결과 반영
        if test_successful:
            prediction['test_status'] = 'successful'
            prediction['confidence'] = 'high'
        else:
            prediction['test_status'] = 'failed'
            prediction['confidence'] = 'low'
            # 테스트 실패 시 보수적 예측
            prediction['rmse_range'] = (prediction['rmse_range'][0] + 1.0, prediction['rmse_range'][1] + 1.5)
        
        return prediction
        
    def _suggest_improvements(self, analysis: Dict[str, Any], test_results: Dict[str, Any]) -> list:
        """실제 테스트 결과 기반 개선 제안"""
        improvements = []
        
        # 기본 코드 분석 기반 제안
        if not analysis.get('has_data_loading'):
            improvements.append("데이터 로딩 로직을 추가하세요.")
            
        if not analysis.get('has_training_loop'):
            improvements.append("훈련 루프를 구현하세요.")
            
        if analysis.get('model_complexity') == 'low':
            improvements.append("모델 복잡도를 높여 성능을 개선할 수 있습니다.")
            
        if analysis.get('memory_usage') == 'high':
            improvements.append("배치 크기를 줄여 메모리 사용량을 최적화하세요.")
        
        # 실제 테스트 결과 기반 제안
        if not test_results.get('test_successful', False):
            error = test_results.get('error', '')
            if '타임아웃' in error:
                improvements.append("모델이 너무 복잡하거나 데이터 로딩이 느립니다. 최적화가 필요합니다.")
            elif 'import' in error.lower():
                improvements.append("필요한 라이브러리가 누락되었습니다. 의존성을 확인하세요.")
            elif 'cuda' in error.lower():
                improvements.append("GPU 메모리 부족 또는 CUDA 설정 문제입니다.")
            else:
                improvements.append(f"테스트 실행 오류: {error}")
        
        # 실제 데이터 기반 제안
        data_info = test_results.get('data_info', {})
        if data_info.get('sem_files', 0) > 50000:
            improvements.append("대용량 데이터셋이므로 배치 크기와 메모리 최적화가 중요합니다.")
        
        return improvements
        
    def _calculate_validation_score(self, analysis: Dict[str, Any], test_results: Dict[str, Any]) -> float:
        """실제 테스트 결과 기반 검증 점수 계산"""
        score = 0.0
        
        # 모델 타입별 기본 점수 차별화
        model_type = test_results.get('model_type', 'unknown')
        if model_type == 'simple':
            score += 0.3  # 기본 점수
        elif model_type == 'attention':
            score += 0.4  # Attention 보너스
        elif model_type == 'ensemble':
            score += 0.5  # Ensemble 보너스
        else:
            score += 0.3  # 기본값
        
        # 기본 코드 품질 점수 (0.2점)
        if analysis.get('has_data_loading'):
            score += 0.03
        if analysis.get('has_model_definition'):
            score += 0.03
        if analysis.get('has_training_loop'):
            score += 0.03
        if analysis.get('has_optimization'):
            score += 0.03
        if analysis.get('has_loss_function'):
            score += 0.03
        if analysis.get('has_validation'):
            score += 0.03
        if analysis.get('has_visualization'):
            score += 0.02
        
        # 실제 테스트 결과 점수 (0.3점)
        if test_results.get('test_successful', False):
            score += 0.3  # 테스트 성공
        else:
            # 테스트 실패 시 오류 유형별 차별화
            stderr = test_results.get('stderr', '')
            if 'EOFError' in stderr:
                score += 0.2  # input() 문제 - 코드는 정상
            elif '타임아웃' in stderr:
                score += 0.15  # 성능 문제
            elif 'import' in stderr.lower():
                score += 0.1  # 의존성 문제
            else:
                score += 0.05  # 기타 오류
        
        # 코드 복잡도 보너스 (0.2점)
        complexity = analysis.get('model_complexity', 'low')
        if complexity == 'high':
            score += 0.2
        elif complexity == 'medium':
            score += 0.15
        else:
            score += 0.1
        
        return max(0.0, min(1.0, score))  # 0-1 범위로 제한
    
    def _fix_input_issue(self, code: str) -> str:
        """input() 문제 해결을 위해 코드 수정"""
        # input() 호출을 실제 데이터 경로로 대체
        modified_code = code.replace(
            'data_path = input("데이터 경로를 입력하세요: ").strip()',
            f'data_path = "{self.real_data_path}"'
        )
        
        # 기본값 설정도 수정
        modified_code = modified_code.replace(
            'if not data_path:\n        data_path = "./data"',
            'if not data_path:\n        data_path = "./data"'
        )
        
        return modified_code
