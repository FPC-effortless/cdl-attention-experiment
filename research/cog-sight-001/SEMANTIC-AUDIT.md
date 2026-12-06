# SIGHT semantic repair final development audit — 2026-12-06
SIGHT-002 all six fits complete, 25010 presentations each. Original, factorized, balanced mAP50 fractions by seed17/29/43:
original .005541270873476877/.010638241681395304/.005705910418897496
factorized .022493986844600203/.028558644876929412/.02700899525184423
balanced .0392559729715343/.029333182933494222/.039918678747212236.
Balanced recall .21017414833428458/.19608289681309543/.1944644399294893. No parameter change (171809), matched image-order hashes. Improvement consistent, absolute gate fails. All validation already exposed; no protected test.
Independent offline prediction replay on artifacts 15996992568,15997361350,15997326762,15997657424,15998915412,15998930933,15997844228,15999067200,15998169786. Every original mAP replay agrees to 1e-10 (observed exact). 2510 images per run, 6307 nondifficult objects. Mean diagnostics original/factorized/balanced:
person fraction .9583727589641434/.658316733067729/.46682851925630814;
nonzero AP classes 3.6666666666666665/14/17.666666666666668;
top64 IoU50 coverage .546271338724/.544104434227/.532847101105;
top10 coverage .19734686/.28555573/.31906347;
small area<.02 coverage .00878553/.01550388/.01059432;
conditional class accuracy .352046904774/.413101499884/.423325739687.
Exploratory fixed class-aware NMS IoU>.5 on saved top64 lists: mean mAP .007320124408/.027392871976/.039287675140. No new predictions or training. Post-hoc validation only, not an independent result. It removes duplicates without fixing localization. Raw JSON and executed script saved to Drive and library (sight_prediction_audit.json/.py). Equivalent source at prediction_audit.py.
Coarse multiscale seed43 finished mAP .017979142028595557; small coverage 18/1290; medium1179/2580; large2251/2437. Other coarse seeds 17/29 had 7/1290 each. Fine pyramid17 still in progress. First objective-matched local seed17 completed: mAP .022440072401612512, recall .15103036849726353, 38016 B retained feature state, 3.0828335 ms model-only latency. Paired relational .022493986844600203, recall .1279207021166005, 70784 B retained feature+workspace, 2.742797999985669 ms. Same sample-order hash. No meaningful AP advantage, local higher recall, separate CPU timing not hardware-controlled. Other controls pending.
Original Mirage run 47671171184 still active, no score or logs available yet. No new training matrix added; finish existing controls before further selection. Three additional model archives saved to both persistent destinations; total 40 archive packages over thread plus audit code/results. Joint research index inaccessible; full GPU training not executed.