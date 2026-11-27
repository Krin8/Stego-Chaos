from pathlib import Path
p=Path('audit/round6_mri')
s=Path('audit/round5/common.py').read_text()
s=s.replace("'/Ground/','/labels/','scoring_masks','phase0_label_records'", "'/Ground/','/labels/','/masks/','scoring_masks','phase0_label','results.json','summary.json'")
s=s.replace("['normalize','geometry','finish','side_components']", "['normalize','geometry','finish','side_components','select_n2']")
(p/'common.py').write_text(s)
