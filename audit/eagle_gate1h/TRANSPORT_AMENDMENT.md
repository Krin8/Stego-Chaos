# Transport recovery before predictions or label reads

The first attempt waited on cloud-only audit/naming/inductive_s0_centers.npy. Process80069 was verified and terminated; its launcher exited with the expected RuntimeError. No prediction directory or scoring outputs existed. Original declaration_seal.json and train_predict.log are preserved.

Use the existing local audit/final_pipeline_n3/inductive_seed0_centers.npy instead. SHA256 is5f288520877d4ea6349b4ba705b689ed7babc823b694e61335cbad2a3db172d7, matching the sealed naming centre identity; run.py checks equality against the naming manifest before proceeding. No centre values, method, metric, parameters, or selection rule changed. Original files untouched. Restart from the beginning under execution_seal_v2.json with separately named attempt2 logs; no label access occurred before amendment. Timestamp and amendment hash recorded by launch.py before computation.
