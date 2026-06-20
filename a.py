import os
import re


def fix_imports_in_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    original = content
    changes = []

    # 各种需要修复的导入模式
    patterns = [
        # import xxx -> from . import xxx
        (r'^import config\s*$', 'from . import config'),
        (r'^import models\s*$', 'from . import models'),
        (r'^import factor_engine\s*$', 'from . import factor_engine'),
        (r'^import semantic_retriever\s*$', 'from . import semantic_retriever'),
        (r'^import multi_agent_debate\s*$', 'from . import multi_agent_debate'),
        (r'^import portfolio_optimizer\s*$', 'from . import portfolio_optimizer'),

        # from xxx import yyy -> from .xxx import yyy
        (r'^from config import', 'from .config import'),
        (r'^from models import', 'from .models import'),
        (r'^from factor_engine import', 'from .factor_engine import'),
        (r'^from semantic_retriever import', 'from .semantic_retriever import'),
        (r'^from multi_agent_debate import', 'from .multi_agent_debate import'),
        (r'^from portfolio_optimizer import', 'from .portfolio_optimizer import'),

        # 跨文件夹导入（如果有）
        (r'^from db import', 'from db import'),
        (r'^from auth import', 'from auth import'),
        (r'^from network import', 'from network import'),
    ]

    for pattern, replacement in patterns:
        new_content = re.sub(pattern, replacement, content, flags=re.MULTILINE)
        if new_content != content:
            changes.append(f"  修复: {pattern.strip()}")
            content = new_content

    if content != original:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✅ 已修复: {os.path.basename(filepath)}")
        for change in changes:
            print(change)
        return True
    else:
        print(f"⏭️ 无需修复: {os.path.basename(filepath)}")
        return False


def main():
    print("=" * 50)
    print("修复 ai_core 所有文件的导入")
    print("=" * 50)

    ai_core_dir = "ai_core"
    if not os.path.exists(ai_core_dir):
        print(f"❌ 找不到 {ai_core_dir} 文件夹")
        return

    files = [f for f in os.listdir(ai_core_dir) if f.endswith('.py')]
    fixed_count = 0

    for f in files:
        filepath = os.path.join(ai_core_dir, f)
        if fix_imports_in_file(filepath):
            fixed_count += 1

    print("=" * 50)
    print(f"修复完成！共修复 {fixed_count} 个文件")


if __name__ == "__main__":
    main()