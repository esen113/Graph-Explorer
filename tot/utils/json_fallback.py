import json
import re
from typing import Any

__all__ = ["safe_json_loads", "safe_strip_quotes"]

_BRACE = re.compile(r'\{[^{}]+\}')
_BRACKET = re.compile(r'\[[^\[\]]+\]')


def _extract_block(txt: str) -> str | None:
    """\
    从 txt 中提取第一段平衡的 {...} 或 [...].
    """
    for pattern in (_BRACKET, _BRACE):
        m = pattern.search(txt)
        if m:
            return m.group(0)
    return None


def safe_strip_quotes(s: str) -> str:
    """Strip whitespace and enclosing quotes from a string."""
    s = str(s).strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1]
    return s.strip()


def safe_json_loads(raw: Any) -> Any:
    """\
    尝试把 LLM 的输出 parse 成 python 对象.
    1. 直接 json.loads
    2. 栈式提取 [...]/ {...} 再 loads
    3. {{ }} → { } 旧 Prompt 兼容
    失败抛 ValueError
    """
    if isinstance(raw, (dict, list)):
        return raw

    txt = str(raw).strip()
    try:
        return json.loads(txt)
    except Exception:
        blk = _extract_block(txt)
        if blk:
            try:
                return json.loads(blk)
            except Exception:
                pass
        fixed = txt.replace("{{", "{").replace("}}", "}")
        if fixed != txt:
            return json.loads(fixed)
        raise ValueError("safe_json_loads failed")

