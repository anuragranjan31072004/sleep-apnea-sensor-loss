# Protocol for the Athens test (written on 30 December 2026, before any estimate was computed for these patients)

**Data.** PSG-Audio version 3 (Science Data Bank, doi 10.11922/sciencedb.00345; CC BY 4.0), read from a public mirror. 287 patients, Sismanoglio General Hospital, Athens. Never used for training, tuning or method design in this project.
**Inclusion.** Same as Boston: at least 3 h of scored sleep and 4 h of scoring. Because the nights are short (diagnostic part of a split night), a second set with at least 2 h of sleep is reported as a sensitivity analysis.
**Reference.** Hospital scoring as released (original, not "clean" files). Apneas and hypopneas whose midpoint is in a sleep epoch, per hour of sleep.
**Sensors.** Oximeter; airflow = nasal pressure cannula, as in home tests; effort = chest and abdomen belts; ECG.
**Frozen.** The ten networks, the feature scaling, the interval learned on the 974 Boston patients (two-part and stricter level) and the report-or-repeat rule. Nothing is refitted on Athens for the main result.
**Main results.** (1) error, bias by severity and coverage of the 90% interval with no local data; (2) the same with SpO2 hidden and with random failures; (3) missed (AHI >= 15 reported below 15), overcalled (AHI < 15 reported 15 or above), repeats.
**Secondary.** Coverage after 10, 25 and 50 local scored nights (repeated random draws, tested on the others); real channel failures logged by the recording system.
**Rule.** Everything is reported, whatever it shows. Any later change is labelled as made after seeing Athens.
