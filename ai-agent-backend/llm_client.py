"""
Simple LLM client wrapper that supports Google Generative AI (Gemini) via the
Generative Language REST API (API key) and falls back to OpenAI Chat Completions
via the OpenAI REST endpoint when an OpenAI key is provided.

Usage:
    from llm_client import generate_text
    text = generate_text("Write a short product summary for a laptop.")

Environment variables:
  - GEMINI_API_KEY: API key for Google Generative Language API (preferred)
  - GEMINI_MODEL: model name for Gemini (e.g. "models/gemini-1.5" or "models/text-bison-001")
  - OPENAI_API_KEY: fallback OpenAI API key (if GEMINI_API_KEY not present)

The function returns the model output (string) or raises an exception on HTTP errors.
"""

import os
import requests
from typing import Optional

DEFAULT_GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'models/text-bison-001')


class LLMError(Exception):
    pass


def _call_gemini(prompt: str, model: str = DEFAULT_GEMINI_MODEL, api_key: Optional[str] = None,
                 temperature: float = 0.2, max_output_tokens: int = 512) -> str:
    api_key = api_key or os.getenv('GEMINI_API_KEY')
    if not api_key:
        raise LLMError('GEMINI_API_KEY not set')

    # Use the newer generateContent endpoint for Gemini models
    base = 'https://generativelanguage.googleapis.com/v1beta'
    # Add models/ prefix if not already present
    if not model.startswith('models/'):
        model = f'models/{model}'
    url = f"{base}/{model}:generateContent?key={api_key}"

    payload = {
        'contents': [{
            'parts': [{'text': prompt}]
        }],
        'generationConfig': {
            'temperature': temperature,
            'maxOutputTokens': max_output_tokens
        }
    }

    resp = requests.post(url, json=payload, timeout=30)
    if resp.status_code != 200:
        raise LLMError(f'Gemini API error {resp.status_code}: {resp.text}')

    data = resp.json()

    # Parse the new Gemini API response format
    try:
        if 'candidates' in data and isinstance(data['candidates'], list) and data['candidates']:
            candidate = data['candidates'][0]
            if 'content' in candidate and 'parts' in candidate['content']:
                parts = candidate['content']['parts']
                if parts and 'text' in parts[0]:
                    return parts[0]['text'].strip()
        
        # Fallback parsing for older format
        if 'candidates' in data and isinstance(data['candidates'], list) and data['candidates']:
            cand = data['candidates'][0]
            if isinstance(cand, dict):
                if 'output' in cand:
                    return cand['output']
                if 'content' in cand:
                    content = cand['content']
                    if isinstance(content, list) and content:
                        return ' '.join([c.get('text', str(c)) if isinstance(c, dict) else str(c) for c in content])
                    return str(content)

        # More fallbacks
        if 'output' in data:
            return data['output']
        if 'text' in data:
            return data['text']
            
    except Exception as e:
        raise LLMError(f'Error parsing Gemini response: {e}')

    # Last resort: stringify the whole response
    raise LLMError('Unable to parse Gemini response: ' + str(data))


def _call_openai(prompt: str, model: str = 'gpt-4o-mini', api_key: Optional[str] = None,
                 temperature: float = 0.2, max_tokens: int = 512) -> str:
    api_key = api_key or os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise LLMError('OPENAI_API_KEY not set')

    url = 'https://api.openai.com/v1/chat/completions'
    headers = {'Authorization': f'Bearer {api_key}'}
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': temperature,
        'max_tokens': max_tokens
    }

    resp = requests.post(url, json=payload, headers=headers, timeout=30)
    if resp.status_code != 200:
        raise LLMError(f'OpenAI API error {resp.status_code}: {resp.text}')

    data = resp.json()
    try:
        return data['choices'][0]['message']['content']
    except Exception as e:
        raise LLMError('Unable to parse OpenAI response: ' + str(e))


def generate_text(prompt: str, *, provider: Optional[str] = None, model: Optional[str] = None,
                  temperature: float = 0.2, max_output_tokens: int = 512) -> str:
    """Generate text using the preferred provider.

    provider: 'gemini' or 'openai' or None. If None, prefers GEMINI_API_KEY then OPENAI_API_KEY.
    model: provider-specific model identifier. If not provided, defaults are used.
    """
    # Determine provider
    provider = (provider or '').lower() or ( 'gemini' if os.getenv('GEMINI_API_KEY') else ('openai' if os.getenv('OPENAI_API_KEY') else None) )

    if provider == 'gemini':
        model = model or os.getenv('GEMINI_MODEL', DEFAULT_GEMINI_MODEL)
        return _call_gemini(prompt, model=model, temperature=temperature, max_output_tokens=max_output_tokens)

    if provider == 'openai':
        model = model or os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
        return _call_openai(prompt, model=model, temperature=temperature, max_tokens=max_output_tokens)

    raise LLMError('No LLM provider configured. Set GEMINI_API_KEY or OPENAI_API_KEY, or pass provider explicitly.')


if __name__ == '__main__':
    # simple manual test (requires env vars)
    try:
        print(generate_text('Write a 2-sentence summary about an affordable laptop', max_output_tokens=120))
    except Exception as e:
        print('LLM test failed:', e)
