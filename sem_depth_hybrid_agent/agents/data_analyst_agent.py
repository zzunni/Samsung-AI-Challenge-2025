#!/usr/bin/env python3
"""
데이터 분석 Agent
"""

import os
import glob
from typing import Dict, Any
from .base_agent import BaseAgent


class DataAnalystAgent(BaseAgent):
    """데이터 분석을 담당하는 Agent"""
    
    def __init__(self, llm_client=None, scientific_client=None):
        super().__init__("DataAnalyst", llm_client)
        self.scientific_client = scientific_client
        
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """데이터 분석 처리"""
        prompt = input_data.get('prompt', '')
        
        # 데이터 경로 추출
        data_path = self._extract_data_path(prompt)
        
        # 데이터 구조 분석
        data_structure = await self._analyze_data_structure(data_path)
        
        # 데이터 품질 분석
        data_quality = await self._analyze_data_quality(data_path)
        
        return {
            'data_path': data_path,
            'data_structure': data_structure,
            'data_quality': data_quality,
            'recommendations': self._generate_recommendations(data_structure, data_quality)
        }
        
    def _extract_data_path(self, prompt: str) -> str:
        """프롬프트에서 데이터 경로 추출 - 실제 데이터 경로 우선"""
        # 실제 데이터 경로 우선 확인
        real_data_paths = [
            "/Users/choeyejun/Downloads/open/train",
            "./data",
            "/content/data",
            "./sample_data"
        ]
        
        for path in real_data_paths:
            if os.path.exists(path):
                print(f"🔍 데이터 경로 확인: {path}")
                # SEM 파일이 있는지 확인
                sem_files = glob.glob(f"{path}/**/SEM/**/*.png", recursive=True)
                if sem_files:
                    print(f"✅ 실제 데이터 발견: {path} ({len(sem_files)}개 SEM 파일)")
                    return path
        
        return './data'  # 기본값
        
    async def _analyze_data_structure(self, data_path: str) -> Dict[str, Any]:
        """데이터 구조 분석"""
        structure = {
            'sem_files': [],
            'depth_files': [],
            'total_files': 0,
            'file_formats': [],
            'image_sizes': []
        }
        
        if os.path.exists(data_path):
            # SEM 파일 찾기
            sem_patterns = [
                f"{data_path}/**/SEM/**/*.png",
                f"{data_path}/**/sem/**/*.png",
                f"{data_path}/**/*sem*.png"
            ]
            
            for pattern in sem_patterns:
                files = glob.glob(pattern, recursive=True)
                structure['sem_files'].extend(files)
                
            # Depth 파일 찾기
            depth_patterns = [
                f"{data_path}/**/Depth/**/*.png",
                f"{data_path}/**/depth/**/*.png",
                f"{data_path}/**/*depth*.png"
            ]
            
            for pattern in depth_patterns:
                files = glob.glob(pattern, recursive=True)
                structure['depth_files'].extend(files)
                
            structure['total_files'] = len(structure['sem_files']) + len(structure['depth_files'])
            
        return structure
        
    async def _analyze_data_quality(self, data_path: str) -> Dict[str, Any]:
        """데이터 품질 분석"""
        # SEM 데이터 확인
        sem_files = glob.glob(f"{data_path}/**/SEM/**/*.png", recursive=True)
        has_sem_data = len(sem_files) > 0
        
        # Depth 데이터 확인 (CSV 기반)
        csv_path = f"{data_path}/average_depth.csv"
        has_csv_data = os.path.exists(csv_path)
        
        # Depth PNG 파일 확인
        depth_files = glob.glob(f"{data_path}/**/Depth/**/*.png", recursive=True)
        has_depth_png = len(depth_files) > 0
        
        has_depth_data = has_csv_data or has_depth_png
        
        # 품질 점수 계산
        quality_score = 0.0
        if has_sem_data:
            quality_score += 0.4
        if has_depth_data:
            quality_score += 0.4
        if len(sem_files) > 1000:  # 대용량 데이터
            quality_score += 0.2
        
        return {
            'has_sem_data': has_sem_data,
            'has_depth_data': has_depth_data,
            'has_csv_data': has_csv_data,
            'sem_file_count': len(sem_files),
            'depth_file_count': len(depth_files),
            'data_balance': 'balanced' if has_sem_data and has_depth_data else 'unbalanced',
            'quality_score': min(1.0, quality_score)
        }
        
    def _generate_recommendations(self, structure: Dict[str, Any], quality: Dict[str, Any]) -> list:
        """데이터 분석 기반 권장사항 생성"""
        recommendations = []
        
        if structure['total_files'] == 0:
            recommendations.append("데이터가 없습니다. 샘플 데이터를 생성하거나 데이터 경로를 확인하세요.")
        elif structure['total_files'] < 100:
            recommendations.append("데이터가 부족합니다. 더 많은 데이터를 확보하거나 데이터 증강을 고려하세요.")
        else:
            recommendations.append("충분한 데이터가 있습니다. 고급 모델을 사용할 수 있습니다.")
            
        if not quality['has_sem_data']:
            recommendations.append("SEM 데이터가 없습니다.")
        if not quality['has_depth_data']:
            recommendations.append("Depth 데이터가 없습니다.")
            
        return recommendations
