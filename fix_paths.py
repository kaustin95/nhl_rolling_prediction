#!/usr/bin/env python3
"""
Script to fix all hardcoded relative paths in the project to use PROJECT_ROOT
"""
import re
from pathlib import Path

# Files to fix and their patterns
files_to_fix = [
    'scripts/add_game_winner_to_master.py',
    'scripts/calculate_pregame_odds.py',
    'scripts/pull_full_season_schedule.py',
    'scripts/pull_historic_match_level_cache.py',
    'scripts/pull_schedule.py',
    'scripts/pull_historic_player_level_cache.py',
]

PROJECT_ROOT = Path(__file__).parent

def fix_file(filepath):
    """Fix relative paths in a single file"""
    full_path = PROJECT_ROOT / filepath
    if not full_path.exists():
        print(f"Skipping {filepath} - not found")
        return
    
    with open(full_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    original_content = content
    
    # Check if PROJECT_ROOT is already defined
    has_project_root = 'PROJECT_ROOT' in content
    
    # Add PROJECT_ROOT definition if not present
    if not has_project_root:
        # Find the imports section
        import_match = re.search(r'(from pathlib import Path.*?\n)', content)
        if import_match:
            # Add PROJECT_ROOT after pathlib import
            insert_pos = import_match.end()
            project_root_def = '\n# Get project root directory\nPROJECT_ROOT = Path(__file__).resolve().parent.parent\n'
            content = content[:insert_pos] + project_root_def + content[insert_pos:]
        else:
            # Add at the top after docstring
            docstring_end = content.find('"""', 3)
            if docstring_end > 0:
                insert_pos = content.find('\n', docstring_end + 3)
                if insert_pos > 0:
                    project_root_def = '\nfrom pathlib import Path\n\n# Get project root directory\nPROJECT_ROOT = Path(__file__).resolve().parent.parent\n'
                    content = content[:insert_pos + 1] + project_root_def + content[insert_pos + 1:]
    
    # Replace Path('../...') with PROJECT_ROOT / '...'
    content = re.sub(
        r"Path\(['\"]\.\./(.*?)['\"]\)",
        lambda m: f"PROJECT_ROOT / '{m.group(1)}'",
        content
    )
    
    # Replace f'../...' with PROJECT_ROOT / f'...'
    content = re.sub(
        r"['\"]\.\./(.*?)['\"]",
        lambda m: f"PROJECT_ROOT / '{m.group(1)}'",
        content
    )
    
    if content != original_content:
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"✓ Fixed {filepath}")
    else:
        print(f"- No changes needed for {filepath}")

if __name__ == '__main__':
    print("Fixing hardcoded paths...")
    for file in files_to_fix:
        fix_file(file)
    print("\nDone!")
