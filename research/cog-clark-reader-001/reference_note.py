"""Append the secondary, deliberately unmatched trained-reader reference."""
import json
from pathlib import Path
p=Path('REPORT.md')
s=p.read_text().split('\n## QA-trained reference (secondary)\n')[0]
r=json.loads(Path('evidence/REFERENCE.json').read_text())
o=r['results']['max_margin'];c=o['changed'];z=o['stable'];u=r['results']['rank1']['changed']
s+=f"""
## QA-trained reference (secondary)
After the primary runs were launched, a public [{r['model']} checkpoint](https://huggingface.co/{r['model']}/tree/{r['revision']}) was added as an unmatched competence control, not as an architecture or efficiency comparison. It has {r['model_parameters']:,} parameters, materially larger than the 1.7M backbones, with much more task-specific training. It received the identical selected passage text and no labels; its own tokenizer and span scorer were used. Top-five max-margin: **{c['both']}/{c['paired_n']}** complete changed pairs; **{c['em']}/{c['n']}** updated answers, **{z['em']}/{z['n']}** stable answers, and **{c['stale']}** stale outputs. Top-one: **{u['both']}/{u['paired_n']}** complete changed pairs and **{u['em']}/{u['n']}** updated answers. The difference distinguishes readout competence from source availability; it does not establish gains from persisted state, COG's attainable limit, or the speed of either model.
"""
p.write_text(s)
