#!/usr/bin/env python3
"""
기본 Agent 클래스
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseAgent(ABC):
    """모든 Agent의 기본 클래스"""
    
    def __init__(self, name: str, llm_client=None, **kwargs):
        self.name = name
        self.llm_client = llm_client
        self.status = "idle"
        self.results = {}
        
    @abstractmethod
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Agent의 주요 처리 로직"""
        pass
        
    async def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Agent 실행"""
        self.status = "running"
        try:
            result = await self.process(input_data)
            self.results = result
            self.status = "completed"
            return result
        except Exception as e:
            self.status = "error"
            raise e
            
    def get_status(self) -> Dict[str, Any]:
        """Agent 상태 반환"""
        return {
            "name": self.name,
            "status": self.status,
            "results": self.results
        }

