#!/usr/bin/env python3
"""
LLM 클라이언트 (MCP)
"""

import os
import aiohttp
import json
from typing import Dict, Any, Optional


class ClaudeLLMClient:
    """Claude LLM 클라이언트"""
    
    def __init__(self):
        self.connected = False
        self.api_key = os.getenv('ANTHROPIC_API_KEY')
        self.model = os.getenv('CLAUDE_MODEL', 'claude-sonnet-4-20250514')
        self.base_url = "https://api.anthropic.com/v1/messages"
        
    async def connect(self):
        """연결"""
        if not self.api_key:
            print("⚠️ ANTHROPIC_API_KEY가 설정되지 않았습니다.")
            print("   환경 변수에 ANTHROPIC_API_KEY를 설정하거나 .env 파일을 확인하세요.")
            self.connected = False
            return
            
        self.connected = True
        print("✅ Claude LLM 클라이언트 연결됨")
        print(f"   모델: {self.model}")
        print(f"   API Key: {self.api_key[:20]}...")
        
    async def disconnect(self):
        """연결 해제"""
        self.connected = False
        print("🔌 Claude LLM 클라이언트 연결 해제됨")
        
    async def generate_text(self, prompt: str, **kwargs) -> str:
        """텍스트 생성"""
        if not self.connected:
            raise Exception("클라이언트가 연결되지 않았습니다.")
            
        if not self.api_key:
            return f"API Key 없음 - 모의 응답: {prompt[:50]}..."
            
        try:
            headers = {
                "x-api-key": self.api_key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01"
            }
            
            data = {
                "model": self.model,
                "max_tokens": kwargs.get('max_tokens', 1000),
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(self.base_url, headers=headers, json=data) as response:
                    if response.status == 200:
                        result = await response.json()
                        return result['content'][0]['text']
                    else:
                        error_text = await response.text()
                        return f"API 오류 ({response.status}): {error_text}"
                        
        except Exception as e:
            return f"Claude API 호출 실패: {str(e)}"
        
    async def analyze_code(self, code: str) -> Dict[str, Any]:
        """코드 분석"""
        if not self.connected or not self.api_key:
            return {
                'complexity': 'medium',
                'quality_score': 0.8,
                'suggestions': ['API Key 없음 - 기본 분석']
            }
            
        prompt = f"""
다음 Python 코드를 분석해주세요:

```python
{code}
```

다음 항목들을 평가해주세요:
1. 코드 복잡도 (low/medium/high)
2. 품질 점수 (0.0-1.0)
3. 개선 제안사항

JSON 형태로 응답해주세요:
{{
    "complexity": "medium",
    "quality_score": 0.8,
    "suggestions": ["제안사항1", "제안사항2"]
}}
"""
        
        try:
            analysis_text = await self.generate_text(prompt)
            # JSON 파싱 시도
            if "{" in analysis_text and "}" in analysis_text:
                start = analysis_text.find("{")
                end = analysis_text.rfind("}") + 1
                json_str = analysis_text[start:end]
                return json.loads(json_str)
            else:
                return {
                    'complexity': 'medium',
                    'quality_score': 0.8,
                    'suggestions': [analysis_text[:100]]
                }
        except Exception as e:
            return {
                'complexity': 'medium',
                'quality_score': 0.8,
                'suggestions': [f'분석 오류: {str(e)}']
            }
