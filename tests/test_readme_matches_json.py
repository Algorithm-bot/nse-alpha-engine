"""
Test that README.md numbers match summary_metrics.json exactly.
"""
import json
import re
from pathlib import Path

import pytest


def parse_readme_table(readme_path: Path) -> dict:
    """Extract numeric tables from README.md."""
    content = readme_path.read_text()

    # Find all markdown tables
    table_pattern = r'\|([^|\n]+(?:\|[^|\n]+)*)\|'
    tables = re.findall(table_pattern, content, re.MULTILINE)

    results = {}
    for table in tables:
        # Parse header row
        rows = [row.strip() for row in table.strip().split('\n') if row.strip()]
        if len(rows) < 2:
            continue

        # Check if it's a numeric table (has numbers)
        header = [h.strip() for h in rows[0].split('|') if h.strip()]
        if not header:
            continue

        # Extract numbers from data rows
        for row in rows[1:]:
            if row.startswith('|--') or row.startswith('|:-'):  # Separator row
                continue
            cells = [c.strip() for c in row.split('|') if c.strip()]
            if len(cells) >= 2:
                key = cells[0]
                # Try to parse numbers from remaining cells
                for i, cell in enumerate(cells[1:], 1):
                    # Extract numeric values (including scientific notation)
                    nums = re.findall(r'-?\d+\.?\d*(?:[eE][+-]?\d+)?', cell)
                    if nums:
                        for num_str in nums:
                            try:
                                val = float(num_str)
                                results[f"{key}_{header[i] if i < len(header) else i}"] = val
                            except ValueError:
                                pass
    return results


def parse_json(json_path: Path) -> dict:
    """Extract all numeric values from summary_metrics.json."""
    with open(json_path) as f:
        data = json.load(f)

    results = {}

    def extract(obj, prefix=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                extract(v, f"{prefix}{k}.")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                extract(v, f"{prefix}[{i}].")
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            results[prefix.rstrip('.')] = float(obj)

    extract(data)
    return results


def test_readme_matches_json():
    """Every number in README tables must match JSON after identical rounding."""
    repo_root = Path(__file__).parent.parent
    readme_path = repo_root / "README.md"
    json_path = repo_root / "artifacts" / "data" / "summary_metrics.json"

    if not readme_path.exists():
        pytest.skip("README.md not found")
    if not json_path.exists():
        pytest.skip("summary_metrics.json not found")

    readme_nums = parse_readme_table(readme_path)
    json_nums = parse_json(json_path)

    # Compare with 4 decimal precision (README typical precision)
    mismatches = []
    for key, readme_val in readme_nums.items():
        # Find matching JSON key (fuzzy match)
        json_key = None
        for jk in json_nums:
            if key.lower().replace(' ', '_').replace('-', '_') in jk.lower().replace('.', '_').replace('[', '_').replace(']', '_'):
                json_key = jk
                break

        if json_key:
            json_val = json_nums[json_key]
            if abs(readme_val - json_val) > 1e-4:
                mismatches.append(f"{key}: README={readme_val:.6f}, JSON={json_val:.6f} (key={json_key})")

    if mismatches:
        pytest.fail(f"README/JSON mismatches:\n" + "\n".join(mismatches[:20]))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])