"""Check source scope; Lean compilation remains the proof check, not this script."""
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
source = (root / 'formal' / 'Core.lean').read_text()
# Remove nested Lean block comments before inspecting declaration/tactic tokens.
clean = []
i = depth = 0
while i < len(source):
    if source[i:i+2] == '/-':
        depth += 1; i += 2
    elif depth and source[i:i+2] == '-/':
        depth -= 1; i += 2
    elif depth:
        i += 1
    elif source[i:i+2] == '--':
        end = source.find('\n', i)
        i = len(source) if end < 0 else end
    else:
        clean.append(source[i]); i += 1
text = ''.join(clean)
assert depth == 0, 'unclosed comment'
for forbidden in ['sorry', 'admit', 'axiom', 'unsafe', 'native_decide']:
    assert not re.search(r'\b' + forbidden + r'\b', text), forbidden
names = re.findall(r'^theorem\s+(\w+)', text, re.M)
printed = re.findall(r'^#print axioms (\S+)', text, re.M)
assert all(any(x.split('.')[-1] == n for x in printed) for n in names), 'missing axiom report'
print(json.dumps({'theorem_declarations': len(names), 'theorem_names': names,
                  'printed_axiom_reports': printed,
                  'forbidden_proof_shortcuts_found': False,
                  'note': 'This lexical audit does not replace Lean kernel checking.'}, indent=2))
